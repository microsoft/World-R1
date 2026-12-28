"""Wan Flow-GRPO rollout and SDE log-probability utilities for World-R1.

Key guarantees:
- Training rollouts (`deterministic=False` and `noise_level > 0`) sample from the
  reverse Flow-SDE with step-level stochasticity scaled by `noise_level`, and
  compute exact transition log-probabilities under the same kernel used in
  `compute_log_prob`.
- Deterministic evaluation (`deterministic=True` or `noise_level <= 0`) uses the
  scheduler's deterministic ODE path (e.g., UniPC / Euler ODE).
- `kl_reward > 0` properly batches CFG conditioning and uses `torch.allclose`
  rather than tensor boolean assertions.
"""

from __future__ import annotations

import contextlib
import math
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from diffusers.callbacks import MultiPipelineCallbacks, PipelineCallback
from diffusers.utils.torch_utils import randn_tensor

try:
    from diffusers.pipelines.wan.pipeline_wan import WanPipelineOutput
except ImportError:  # pragma: no cover - fallback for minimal diffusers builds

    @dataclass
    class WanPipelineOutput:
        frames: Any


try:
    from flow_grpo.diffusers_patch.noise_visualizer import noise_to_rgb, save_video_mp4

    VISUALIZATION_AVAILABLE = True
except ImportError:
    VISUALIZATION_AVAILABLE = False


def _gaussian_log_prob(
    sample: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Compute per-sample mean Gaussian log-density over all non-batch dimensions."""
    while std.ndim < sample.ndim:
        std = std.unsqueeze(-1)

    safe_std = std.clamp_min(1e-8)
    two_pi = torch.as_tensor(2.0 * math.pi, device=sample.device, dtype=sample.dtype)
    log_prob = (
        -((sample.detach() - mean) ** 2) / (2.0 * (safe_std**2))
        - torch.log(safe_std)
        - 0.5 * torch.log(two_pi)
    )
    zero_var_mask = std <= 1e-8
    if zero_var_mask.any():
        log_prob = torch.where(zero_var_mask, torch.zeros_like(log_prob), log_prob)
    return log_prob.mean(dim=tuple(range(1, log_prob.ndim)))


def _cache_context_or_null(model: Any, name: str):
    if hasattr(model, "cache_context"):
        return model.cache_context(name)
    return contextlib.nullcontext()


def _resolve_step_indices(scheduler: Any, timestep: Union[float, int, torch.Tensor]) -> List[int]:
    """Map scalar or batch timesteps to indices in `scheduler.timesteps`."""
    if not torch.is_tensor(timestep):
        ts = torch.as_tensor([timestep], dtype=torch.float32)
    else:
        ts = timestep.detach().reshape(-1)

    sched_ts = getattr(scheduler, "timesteps", None)
    indices: List[int] = []
    for t_val in ts:
        idx: Optional[int] = None
        if hasattr(scheduler, "index_for_timestep"):
            try:
                idx = int(scheduler.index_for_timestep(t_val))
            except Exception:
                idx = None
        if idx is None:
            if sched_ts is None:
                raise ValueError("Scheduler has no `timesteps`; call `set_timesteps()` first.")
            diffs = (sched_ts.to(device=t_val.device, dtype=torch.float32) - t_val.float()).abs()
            idx = int(torch.argmin(diffs).item())
        indices.append(idx)
    return indices


def _save_latents_vis(
    latents: torch.Tensor,
    output_dir: str,
    step: int,
    name: str,
    max_frames: int = 21,
    fps: int = 12,
    upsample_size: Optional[Tuple[int, int]] = None,
    upsample_interp: str = "linear",
    channels: Tuple[int, int, int] = (0, 1, 2),
    scale: float = 6.0,
    normalize: str = "none",
    save_delta: bool = False,
) -> None:
    """Save latent tensor visualization as MP4 and .npy snapshots."""
    if not VISUALIZATION_AVAILABLE:
        return

    def _normalize_frame(frame: np.ndarray) -> np.ndarray:
        if normalize == "none":
            return frame
        if normalize == "per_frame_std":
            mean = float(frame.mean())
            std = float(frame.std())
            return (frame - mean) / (std + 1e-6)
        if normalize == "global_std":
            return frame
        raise ValueError(f"Unknown `normalize` mode: {normalize!r}")

    try:
        latent = latents[0] if latents.ndim == 5 else latents
        _, num_t, _, _ = latent.shape

        global_mean = float(latent.mean().item()) if normalize == "global_std" else 0.0
        global_std = float(latent.std().item()) if normalize == "global_std" else 1.0

        if num_t > max_frames:
            indices = torch.linspace(0, num_t - 1, max_frames).long()
            latent = latent[:, indices]

        def _render_video(tensor_cthw: torch.Tensor, out_name: str) -> None:
            frames = []
            for t_idx in range(tensor_cthw.shape[1]):
                frame = tensor_cthw[:, t_idx, :, :].float().cpu().numpy()
                if normalize == "global_std":
                    frame = (frame - global_mean) / (global_std + 1e-6)
                else:
                    frame = _normalize_frame(frame)
                frame = frame.transpose(1, 2, 0)
                frame_rgb = noise_to_rgb(frame, channels=list(channels), scale=scale)
                if upsample_size is not None:
                    try:
                        import cv2

                        if upsample_interp == "nearest":
                            interp = cv2.INTER_NEAREST
                        elif upsample_interp == "linear":
                            interp = cv2.INTER_LINEAR
                        else:
                            raise ValueError(f"Unknown `upsample_interp`: {upsample_interp!r}")
                        frame_rgb = cv2.resize(
                            frame_rgb,
                            (upsample_size[1], upsample_size[0]),
                            interpolation=interp,
                        )
                    except ImportError:
                        pass
                frames.append((np.clip(frame_rgb, 0, 1) * 255).astype(np.uint8))

            save_video_mp4(frames, os.path.join(output_dir, f"{out_name}.mp4"), fps=fps)
            np.save(
                os.path.join(output_dir, f"{out_name}.npy"),
                tensor_cthw.float().cpu().numpy().astype(np.float16),
            )

        _render_video(latent, name)
        if save_delta and latent.shape[1] > 1:
            _render_video(latent[:, 1:] - latent[:, :-1], f"{name}_delta")
    except Exception as exc:
        print(f"Warning: Failed to save visualization at step {step}: {exc}")


def sde_step_with_logprob(
    self: Any,
    model_output: torch.FloatTensor,
    timestep: Union[float, int, torch.FloatTensor],
    sample: torch.FloatTensor,
    noise_level: float = 0.7,
    prev_sample: Optional[torch.FloatTensor] = None,
    generator: Optional[Union[torch.Generator, Sequence[torch.Generator]]] = None,
    deterministic: Optional[bool] = None,
    determistic: bool = False,
    return_pixel_log_prob: bool = False,
    return_dt_and_std_dev_t: bool = False,
):
    """Reverse Flow-SDE step with exact Gaussian transition log-probability.

    Implements the standard Flow-GRPO rectified-flow reverse SDE:
        sigma_safe = sigma_max if sigma == 1 else sigma
        std_dev_t  = sqrt(sigma / (1 - sigma_safe)) * noise_level
        dt         = sigma_prev - sigma  (< 0)
        mean       = x_t * (1 + std_dev_t^2 / (2 * sigma) * dt)
                   + v_t * (1 + std_dev_t^2 * (1 - sigma) / (2 * sigma)) * dt
        step_std   = std_dev_t * sqrt(-dt)
        x_{t-1}    = mean + step_std * eps

    When `deterministic=True` or `noise_level <= 0`, reduces to deterministic
    Euler ODE (`mean = x_t + dt * v_t`, zero step noise).
    """
    del return_pixel_log_prob  # preserved for call-site compatibility

    is_deterministic = determistic if deterministic is None else bool(deterministic)
    noise_scale = float(noise_level)
    if prev_sample is not None and generator is not None:
        raise ValueError(
            "Cannot pass both `generator` and `prev_sample`. Ensure at least one is `None`."
        )

    model_output = model_output.float()
    sample = sample.float()
    if prev_sample is not None:
        prev_sample = prev_sample.float()

    step_indices = _resolve_step_indices(self, timestep)
    if len(step_indices) == 1 and sample.shape[0] > 1:
        step_indices = step_indices * sample.shape[0]
    elif len(step_indices) != sample.shape[0]:
        raise ValueError(
            f"Batch size mismatch: got {len(step_indices)} timesteps for batch of size {sample.shape[0]}."
        )

    sigmas = self.sigmas.to(device=sample.device, dtype=torch.float32)
    step_idx_tensor = torch.as_tensor(step_indices, device=sample.device, dtype=torch.long)
    sigma = sigmas[step_idx_tensor]
    next_idx_tensor = step_idx_tensor + 1
    in_bounds = next_idx_tensor < sigmas.shape[0]
    sigma_prev = torch.where(
        in_bounds,
        sigmas[next_idx_tensor.clamp_max(sigmas.shape[0] - 1)],
        torch.zeros_like(sigma),
    )

    view_shape = (-1,) + (1,) * (sample.ndim - 1)
    sigma = sigma.view(view_shape)
    sigma_prev = sigma_prev.view(view_shape)
    dt = sigma_prev - sigma  # negative during denoising
    sqrt_neg_dt = torch.sqrt((-dt).clamp_min(0.0))

    # Avoid singularity at sigma == 1.0 by using the second sigma value (standard Flow-GRPO trick).
    sigma_max = sigmas[1].item() if sigmas.shape[0] > 1 else min(float(sigmas[0].item()), 0.999)
    sigma_max = min(max(float(sigma_max), 1e-4), 1.0 - 1e-4)
    sigma_for_denom = torch.where(sigma >= 1.0 - 1e-6, torch.full_like(sigma, sigma_max), sigma)
    sigma_safe_pos = sigma.clamp_min(1e-5)

    use_sde = (not is_deterministic) and (noise_scale > 0.0)
    if use_sde:
        std_dev_t = torch.sqrt(sigma_safe_pos / (1.0 - sigma_for_denom).clamp_min(1e-5)) * noise_scale
        drift_coeff = (std_dev_t**2) / (2.0 * sigma_safe_pos)
        prev_sample_mean = (
            sample * (1.0 + drift_coeff * dt)
            + model_output * (1.0 + drift_coeff * (1.0 - sigma)) * dt
        )
    else:
        std_dev_t = torch.zeros_like(sigma)
        prev_sample_mean = sample + dt * model_output

    step_std = std_dev_t * sqrt_neg_dt

    if prev_sample is None:
        if not use_sde:
            prev_sample = prev_sample_mean
        else:
            variance_noise = randn_tensor(
                model_output.shape,
                generator=generator,
                device=model_output.device,
                dtype=model_output.dtype,
            )
            prev_sample = prev_sample_mean + step_std * variance_noise

    log_prob = _gaussian_log_prob(prev_sample, prev_sample_mean, step_std)

    if return_dt_and_std_dev_t:
        return prev_sample, log_prob, prev_sample_mean, std_dev_t, sqrt_neg_dt
    return prev_sample, log_prob, prev_sample_mean, step_std


def _predict_wan_velocity(
    current_model: Any,
    latent_model_input: torch.Tensor,
    timestep: torch.Tensor,
    prompt_embeds: torch.Tensor,
    negative_prompt_embeds: Optional[torch.Tensor],
    do_cfg: bool,
    guidance_scale: float,
    attention_kwargs: Optional[Dict[str, Any]],
) -> torch.Tensor:
    with _cache_context_or_null(current_model, "cond"):
        noise_pred = current_model(
            hidden_states=latent_model_input,
            timestep=timestep,
            encoder_hidden_states=prompt_embeds,
            attention_kwargs=attention_kwargs,
            return_dict=False,
        )[0]

    if do_cfg:
        if negative_prompt_embeds is None:
            raise ValueError("`negative_prompt_embeds` must be provided when CFG is enabled.")
        with _cache_context_or_null(current_model, "uncond"):
            noise_uncond = current_model(
                hidden_states=latent_model_input,
                timestep=timestep,
                encoder_hidden_states=negative_prompt_embeds,
                attention_kwargs=attention_kwargs,
                return_dict=False,
            )[0]
        noise_pred = noise_uncond + guidance_scale * (noise_pred - noise_uncond)

    return noise_pred


@torch.no_grad()
def wan_pipeline_with_logprob(
    self: Any,
    prompt: Optional[Union[str, List[str]]] = None,
    negative_prompt: Optional[Union[str, List[str]]] = None,
    height: int = 480,
    width: int = 832,
    num_frames: int = 81,
    num_inference_steps: int = 50,
    guidance_scale: float = 5.0,
    guidance_scale_2: Optional[float] = None,
    num_videos_per_prompt: int = 1,
    generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    latents: Optional[torch.Tensor] = None,
    prompt_embeds: Optional[torch.Tensor] = None,
    negative_prompt_embeds: Optional[torch.Tensor] = None,
    output_type: Optional[str] = "np",
    return_dict: bool = True,
    attention_kwargs: Optional[Dict[str, Any]] = None,
    callback_on_step_end: Optional[
        Union[Callable[[int, int, Dict], None], PipelineCallback, MultiPipelineCallbacks]
    ] = None,
    callback_on_step_end_tensor_inputs: Optional[List[str]] = None,
    max_sequence_length: int = 512,
    noise_level: float = 0.7,
    deterministic: Optional[bool] = None,
    determistic: bool = False,
    sde_step_indices: Optional[Sequence[int]] = None,
    kl_reward: float = 0.0,
    return_pixel_log_prob: bool = False,
    use_camera_trajectory: bool = False,
    save_latents_vis: bool = False,
    vis_output_dir: Optional[str] = None,
    vis_fps: int = 12,
    vis_max_frames: int = 16,
    vis_upsample_size: Optional[Tuple[int, int]] = None,
    vis_upsample_interp: str = "nearest",
    vis_noise_scale: float = 5.0,
    vis_normalize: str = "none",
    vis_save_delta: bool = True,
):
    """Run Wan denoising rollout while recording latent trajectory, SDE log-probs, and optional KL."""
    is_deterministic = determistic if deterministic is None else bool(deterministic)

    if callback_on_step_end_tensor_inputs is None:
        callback_on_step_end_tensor_inputs = ["latents"]
    if isinstance(callback_on_step_end, (PipelineCallback, MultiPipelineCallbacks)):
        callback_on_step_end_tensor_inputs = callback_on_step_end.tensor_inputs

    # 1. Validate inputs
    self.check_inputs(
        prompt,
        negative_prompt,
        height,
        width,
        prompt_embeds,
        negative_prompt_embeds,
        callback_on_step_end_tensor_inputs,
    )

    if num_frames % self.vae_scale_factor_temporal != 1:
        num_frames = num_frames // self.vae_scale_factor_temporal * self.vae_scale_factor_temporal + 1
    num_frames = max(num_frames, 1)

    self._guidance_scale = guidance_scale
    self._guidance_scale_2 = guidance_scale_2
    self._attention_kwargs = attention_kwargs
    self._current_timestep = None
    self._interrupt = False

    device = self._execution_device

    # 2. Batch size
    if prompt is not None and isinstance(prompt, str):
        batch_size = 1
    elif prompt is not None and isinstance(prompt, list):
        batch_size = len(prompt)
    else:
        batch_size = prompt_embeds.shape[0]

    # 3. Encode prompt
    prompt_embeds, negative_prompt_embeds = self.encode_prompt(
        prompt=prompt,
        negative_prompt=negative_prompt,
        do_classifier_free_guidance=self.do_classifier_free_guidance,
        num_videos_per_prompt=num_videos_per_prompt,
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
        max_sequence_length=max_sequence_length,
        device=device,
    )

    transformer_2 = getattr(self, "transformer_2", None)
    transformer_dtype = (
        self.transformer.dtype
        if self.transformer is not None
        else transformer_2.dtype
    )
    prompt_embeds = prompt_embeds.to(transformer_dtype)
    if negative_prompt_embeds is not None:
        negative_prompt_embeds = negative_prompt_embeds.to(transformer_dtype)

    # 4. Prepare timesteps
    self.scheduler.set_timesteps(num_inference_steps, device=device)
    timesteps = self.scheduler.timesteps

    # 5. Prepare initial latents
    num_channels_latents = self.transformer.config.in_channels
    if latents is None:
        if use_camera_trajectory:
            if prompt is None:
                raise ValueError(
                    "`use_camera_trajectory=True` requires `prompt` when `latents` is None."
                )
            from flow_grpo.diffusers_patch.camera_trajectory_utils import prepare_latents_with_camera

            latents = prepare_latents_with_camera(
                prompt=prompt,
                batch_size=batch_size * num_videos_per_prompt,
                num_channels_latents=num_channels_latents,
                height=height,
                width=width,
                num_frames=num_frames,
                dtype=torch.float32,
                device=device,
                generator=generator,
                latents=None,
                vae_scale_factor_temporal=self.vae_scale_factor_temporal,
                frames_per_trajectory=num_frames,
            )
        else:
            latents = self.prepare_latents(
                batch_size * num_videos_per_prompt,
                num_channels_latents,
                height,
                width,
                num_frames,
                torch.float32,
                device,
                generator,
                latents,
            )
    else:
        latents = latents.to(device=device, dtype=torch.float32)

    expected_latent_frames = (num_frames - 1) // self.vae_scale_factor_temporal + 1
    if latents.ndim != 5:
        raise ValueError(f"`latents` must have shape [B, C, T, H, W], got {tuple(latents.shape)}.")
    if latents.shape[2] != expected_latent_frames:
        src_t = latents.shape[2]
        dst_t = expected_latent_frames
        step = (src_t - 1) / (dst_t - 1) if (src_t > 1 and dst_t > 1) else 0.0
        indices = [min(src_t - 1, max(0, round(k * step))) for k in range(dst_t)]
        idx = torch.as_tensor(indices, device=latents.device, dtype=torch.long)
        latents = latents.index_select(2, idx)

    all_latents = [latents.clone()]
    all_log_probs = []
    all_kl = []

    if save_latents_vis and VISUALIZATION_AVAILABLE:
        vis_dir = vis_output_dir or "pipeline_visualization"
        os.makedirs(vis_dir, exist_ok=True)
        _save_latents_vis(
            latents=latents,
            output_dir=vis_dir,
            step=0,
            name="prepared_latents",
            max_frames=vis_max_frames,
            fps=vis_fps,
            upsample_size=vis_upsample_size or (height, width),
            upsample_interp=vis_upsample_interp,
            scale=vis_noise_scale,
            normalize=vis_normalize,
            save_delta=vis_save_delta,
        )

    mask = torch.ones(latents.shape, dtype=torch.float32, device=device)

    # 6. Denoising loop
    scheduler_order = getattr(self.scheduler, "order", 1)
    num_warmup_steps = max(len(timesteps) - num_inference_steps * scheduler_order, 0)
    self._num_timesteps = len(timesteps)

    boundary_ratio = getattr(getattr(self, "config", None), "boundary_ratio", None)
    if boundary_ratio is not None and guidance_scale_2 is None:
        guidance_scale_2 = guidance_scale
    boundary_timestep = (
        boundary_ratio * self.scheduler.config.num_train_timesteps
        if boundary_ratio is not None
        else None
    )

    use_sde = (not is_deterministic) and (float(noise_level) > 0.0)
    sde_step_set = set(int(idx) for idx in sde_step_indices) if sde_step_indices is not None else None

    with self.progress_bar(total=num_inference_steps) as progress_bar:
        for i, t in enumerate(timesteps):
            if getattr(self, "interrupt", False):
                continue

            latents_ori = latents.clone()
            self._current_timestep = t

            if boundary_timestep is None or t >= boundary_timestep:
                current_model = self.transformer
                current_guidance_scale = guidance_scale
            else:
                current_model = transformer_2
                current_guidance_scale = guidance_scale_2

            if current_model is None:
                raise ValueError("No transformer is available for the current denoising stage.")

            current_transformer_dtype = current_model.dtype
            latent_model_input = latents.to(current_transformer_dtype)
            if getattr(getattr(self, "config", None), "expand_timesteps", False):
                temp_ts = (mask[0][0][:, ::2, ::2] * t).flatten()
                timestep = temp_ts.unsqueeze(0).expand(latents.shape[0], -1)
            else:
                timestep = t.expand(latents.shape[0])

            noise_pred = _predict_wan_velocity(
                current_model=current_model,
                latent_model_input=latent_model_input,
                timestep=timestep,
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=negative_prompt_embeds,
                do_cfg=self.do_classifier_free_guidance,
                guidance_scale=current_guidance_scale,
                attention_kwargs=attention_kwargs,
            )

            t_batch = t.expand(latents.shape[0])
            step_uses_sde = use_sde and (sde_step_set is None or i in sde_step_set)
            if step_uses_sde:
                # True Flow-GRPO SDE transition: identical kernel to compute_log_prob().
                latents, log_prob, prev_latents_mean, step_std = sde_step_with_logprob(
                    self.scheduler,
                    noise_pred.float(),
                    t_batch,
                    latents.float(),
                    noise_level=noise_level,
                    generator=generator,
                    deterministic=False,
                    return_pixel_log_prob=return_pixel_log_prob,
                )
            elif use_sde and sde_step_set is not None:
                # MixGRPO hybrid ODE step outside the active SDE window:
                # single-step Euler ODE preserves exact step consistency across SDE transitions.
                latents, log_prob, prev_latents_mean, step_std = sde_step_with_logprob(
                    self.scheduler,
                    noise_pred.float(),
                    t_batch,
                    latents.float(),
                    noise_level=0.0,
                    deterministic=True,
                    return_pixel_log_prob=return_pixel_log_prob,
                )
            else:
                # Deterministic ODE evaluation path (preserves native UniPC quality when available).
                if hasattr(self.scheduler, "step"):
                    latents = self.scheduler.step(
                        noise_pred.float(),
                        t,
                        latents.float(),
                        return_dict=False,
                    )[0]
                _, log_prob, prev_latents_mean, step_std = sde_step_with_logprob(
                    self.scheduler,
                    noise_pred.float(),
                    t_batch,
                    latents_ori.float(),
                    noise_level=0.0,
                    prev_sample=latents.float(),
                    deterministic=True,
                    return_pixel_log_prob=return_pixel_log_prob,
                )

            if callback_on_step_end is not None:
                local_vars = locals()
                callback_kwargs = {k: local_vars[k] for k in callback_on_step_end_tensor_inputs}
                callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)
                if callback_outputs is not None:
                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)
                    negative_prompt_embeds = callback_outputs.pop(
                        "negative_prompt_embeds", negative_prompt_embeds
                    )
                    log_prob = _gaussian_log_prob(
                        latents.float(), prev_latents_mean.float(), step_std.float()
                    )

            prev_latents = latents.clone()
            all_latents.append(prev_latents)
            all_log_probs.append(log_prob)

            # Optional per-step reference KL reward (fixed CFG batching & tensor comparison).
            if kl_reward > 0 and step_uses_sde:
                ref_input = latents_ori.to(current_transformer_dtype)
                disable_ctx = (
                    current_model.disable_adapter()
                    if hasattr(current_model, "disable_adapter")
                    else contextlib.nullcontext()
                )
                with disable_ctx:
                    ref_noise_pred = _predict_wan_velocity(
                        current_model=current_model,
                        latent_model_input=ref_input,
                        timestep=timestep,
                        prompt_embeds=prompt_embeds,
                        negative_prompt_embeds=negative_prompt_embeds,
                        do_cfg=self.do_classifier_free_guidance,
                        guidance_scale=current_guidance_scale,
                        attention_kwargs=attention_kwargs,
                    )

                _, _, ref_prev_latents_mean, ref_step_std = sde_step_with_logprob(
                    self.scheduler,
                    ref_noise_pred.float(),
                    t_batch,
                    latents_ori.float(),
                    noise_level=noise_level,
                    prev_sample=prev_latents.float(),
                    deterministic=False,
                )
                if not torch.allclose(step_std, ref_step_std, atol=1e-6, rtol=1e-5):
                    raise AssertionError("Policy and reference SDE standard deviations diverged.")
                safe_std = step_std.clamp_min(1e-8)
                kl = ((prev_latents_mean - ref_prev_latents_mean) ** 2) / (2.0 * (safe_std**2))
                kl = kl.mean(dim=tuple(range(1, kl.ndim)))
                all_kl.append(kl)
            else:
                all_kl.append(torch.zeros(latents.shape[0], device=latents.device, dtype=torch.float32))

            if i == len(timesteps) - 1 or (
                (i + 1) > num_warmup_steps and (i + 1) % scheduler_order == 0
            ):
                progress_bar.update()

    self._current_timestep = None

    if output_type != "latent":
        decode_latents = latents.to(self.vae.dtype)
        latents_mean = (
            torch.tensor(self.vae.config.latents_mean)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(decode_latents.device, decode_latents.dtype)
        )
        latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(
            1, self.vae.config.z_dim, 1, 1, 1
        ).to(decode_latents.device, decode_latents.dtype)
        decode_latents = decode_latents / latents_std + latents_mean
        video = self.vae.decode(decode_latents, return_dict=False)[0]
        video = self.video_processor.postprocess_video(video, output_type=output_type)
    else:
        video = latents

    self.maybe_free_model_hooks()

    if not return_dict:
        return (video, all_latents, all_log_probs, all_kl)

    return WanPipelineOutput(frames=video), all_latents, all_log_probs, all_kl
