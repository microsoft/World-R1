"""World-R1 Flow-GRPO / DDPO training loop for Wan 2.1 and CogVideoX.

Refactored architecture & key fixes:
- True Flow-GRPO SDE exploration for Wan training rollouts (`deterministic=False`,
  propagating `config.sample.noise_level`) using the exact same transition kernel in
  both rollout and `compute_log_prob` (`ratio == 1.0` before the first update).
- Fixed 5D `compute_kl_loss` reduction over all non-batch dims `(1, 2, 3, 4)`.
- Fixed `DistributedKRepeatSampler` (supports any `num_replicas * batch_size` and
  `num_workers=0` so `set_epoch` takes effect immediately from epoch 0 without needing
  the old `if epoch < 2: continue` workaround).
- Random per-sample timestep permutation aligned across `timesteps`, `latents`,
  `next_latents`, `log_probs`, and `advantages` so `timestep_fraction < 1.0` covers
  all denoising steps uniformly across epochs.
- Proper EMA step timing (only when `accelerator.sync_gradients` is True).
- Clean PEFT adapter disabling via `unwrap_model(transformer, accelerator)`.
- Consistent checkpoint save/resume (`checkpoint-{global_step}` with LoRA, EMA,
  optimizer/accelerator state, and `trainer_state.json`).
- Graceful optional W&B logging (`use_wandb=False` / `WANDB_MODE=disabled` never crashes).
- Honors `config.dynamic_training.skip_3d_rewards` and `config.frames`.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import math
import os
import random
import re
import shutil
import tempfile
import time
from collections import defaultdict
from concurrent import futures
from functools import partial
from typing import Any, Optional

import imageio
import numpy as np
import torch
import tqdm as tqdm_mod
from absl import app, flags
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import CogVideoXDDIMScheduler, CogVideoXPipeline
try:
    from diffusers import WanPipeline
except ImportError:  # diffusers < 0.33.0
    WanPipeline = None
from diffusers.utils.torch_utils import is_compiled_module
from ml_collections import config_flags
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset, Sampler

import flow_grpo.rewards
from flow_grpo.diffusers_patch.camera_trajectory_utils import (
    build_stepwise_delta_callback,
    get_camera_trajectories_for_batch,
    lowpass_latent_delta,
    prepare_latents_with_camera,
    remove_camera_keywords_from_prompts,
)
from flow_grpo.diffusers_patch.cogvideox_pipeline_with_logprob import (
    cogvideox_pipeline_with_logprob,
    ddim_step_with_logprob as cogvideox_ddim_step_with_logprob,
    prepare_cogvideox_latents,
)
from flow_grpo.diffusers_patch.wan_pipeline_with_logprob import (
    sde_step_with_logprob,
    wan_pipeline_with_logprob,
)
from flow_grpo.diffusers_patch.wan_prompt_embedding import encode_prompt
from flow_grpo.ema import EMAModuleWrapper
from flow_grpo.stat_tracking import PerPromptStatTracker

try:
    import wandb
except ImportError:
    wandb = None

tqdm = partial(tqdm_mod.tqdm, dynamic_ncols=True)

FLAGS = flags.FLAGS
config_flags.DEFINE_config_file("config", "config/base.py", "Training configuration.")

logger = get_logger(__name__)

REWARD_TOTAL_KEY = flow_grpo.rewards.REWARD_TOTAL
RAW_REWARD_TOTAL_KEY = "raw_reward_total"
TRAJECTORY_COMPARISON_PATHS_KEY = flow_grpo.rewards.TRAJECTORY_COMPARISON_PATHS


def get_model_family(config) -> str:
    return getattr(config, "model_family", "wan")


def is_cogvideox_pipeline(pipeline) -> bool:
    if isinstance(pipeline, CogVideoXPipeline):
        return True
    return getattr(pipeline, "model_family", None) == "cogvideox"


def get_text_max_length(config) -> int:
    return int(getattr(config, "text_max_length", 512))


def mean_all_non_batch(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.mean(dim=tuple(range(1, tensor.ndim)))


def _wandb_enabled(config, accelerator: Optional[Accelerator] = None) -> bool:
    if not getattr(config, "use_wandb", True):
        return False
    if wandb is None:
        return False
    if os.environ.get("WANDB_MODE", "").strip().lower() == "disabled":
        return False
    if accelerator is not None and not getattr(accelerator, "trackers", None):
        return False
    return True


def _safe_log(
    accelerator: Accelerator,
    payload: dict[str, Any],
    step: int,
    save_dir: Optional[str] = None,
) -> None:
    if getattr(accelerator, "trackers", None):
        accelerator.log(payload, step=step)
    if accelerator.is_main_process:
        scalar_items = {
            k: round(float(v), 6)
            for k, v in payload.items()
            if isinstance(v, (int, float, np.floating, np.integer))
        }
        if scalar_items:
            summary = " | ".join(f"{k}={v}" for k, v in scalar_items.items())
            print(f"[step={step}] {summary}", flush=True)
            if save_dir:
                try:
                    os.makedirs(save_dir, exist_ok=True)
                    with open(os.path.join(save_dir, "metrics.jsonl"), "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"step": int(step), **scalar_items}) + "\n")
                except Exception:
                    pass


def compute_kl_loss(
    prev_sample_mean: torch.Tensor,
    prev_sample_mean_ref: torch.Tensor,
    std_dev_t: torch.Tensor,
    dt_ref: torch.Tensor,
    model_family: str,
) -> torch.Tensor:
    """Compute isotropic Gaussian KL between policy and reference transition means.

    Reduces over ALL non-batch dimensions (including width on 5D `[B, C, T, H, W]`
    video latents) and returns a scalar mean across the batch.
    """
    diff_sq = (prev_sample_mean.float() - prev_sample_mean_ref.float()) ** 2
    if model_family == "wan":
        noise_std = (std_dev_t.float() * dt_ref.float()).clamp_min(1e-8)
    else:
        noise_std = std_dev_t.float().clamp_min(1e-8)

    while noise_std.ndim < diff_sq.ndim:
        noise_std = noise_std.unsqueeze(-1)

    per_sample_kl = mean_all_non_batch(diff_sq / (2.0 * (noise_std**2)))
    return per_sample_kl.mean()


def prepare_model_latents_for_rollout(pipeline, latents: torch.Tensor, num_frames: int) -> torch.Tensor:
    del num_frames
    if not is_cogvideox_pipeline(pipeline):
        return latents
    prepared, _ = prepare_cogvideox_latents(
        latents,
        in_channels=pipeline.transformer.config.in_channels,
        patch_size_t=getattr(pipeline.transformer.config, "patch_size_t", None),
    )
    return prepared


def add_camera_trajectory_metadata(metadatas, camera_trajectory):
    if not isinstance(metadatas, list):
        return metadatas
    if isinstance(camera_trajectory, list) and len(camera_trajectory) == len(metadatas):
        camera_trajectories = camera_trajectory
    else:
        camera_trajectories = [camera_trajectory] * len(metadatas)
    updated = []
    for metadata, item_camera_trajectory in zip(metadatas, camera_trajectories):
        new_metadata = dict(metadata) if isinstance(metadata, dict) else {}
        new_metadata["camera_trajectory"] = item_camera_trajectory
        updated.append(new_metadata)
    return updated


def prepare_rollout_latents_and_callback(
    pipeline,
    prompt,
    batch_size: int,
    num_channels_latents: int,
    height: int,
    width: int,
    num_frames: int,
    dtype: torch.dtype,
    device: torch.device,
    vae_scale_factor_temporal: int,
    frames_per_trajectory: int,
    force_camera_movement,
    noise_wrap_compute_dtype: str,
    noise_downtemp_interp: str,
    noise_downspatial_mode: str,
    noise_degradation: float,
    noise_wrap_flow_scale: int,
    wrap_strength: Optional[float],
    wrap_injection_mode: str,
    delta_lowpass_kernel: int,
    stepwise_guidance_steps: int,
    camera_trajectories,
    detected_movements_batch,
    debug_precompress_vis_dir: Optional[str] = None,
):
    common_kwargs = dict(
        prompt=prompt,
        batch_size=batch_size,
        num_channels_latents=num_channels_latents,
        height=height,
        width=width,
        num_frames=num_frames,
        dtype=dtype,
        device=device,
        vae_scale_factor_temporal=vae_scale_factor_temporal,
        frames_per_trajectory=frames_per_trajectory,
        force_camera_movement=force_camera_movement,
        remove_camera_keywords_from_prompt=False,
        noise_wrap_compute_dtype=noise_wrap_compute_dtype,
        noise_downtemp_interp=noise_downtemp_interp,
        noise_downspatial_mode=noise_downspatial_mode,
        noise_degradation=noise_degradation,
        noise_wrap_flow_scale=noise_wrap_flow_scale,
        camera_trajectories=camera_trajectories,
        detected_movements_batch=detected_movements_batch,
        debug_precompress_vis_dir=debug_precompress_vis_dir,
    )

    if wrap_injection_mode != "stepwise_delta":
        latents = prepare_latents_with_camera(
            **common_kwargs,
            wrap_strength=wrap_strength,
            wrap_injection_mode=wrap_injection_mode,
            delta_lowpass_kernel=delta_lowpass_kernel,
        )
        latents = prepare_model_latents_for_rollout(pipeline, latents, num_frames)
        return latents, None

    wrapped_latents, base_latents = prepare_latents_with_camera(
        **common_kwargs,
        return_base_latents=True,
    )
    wrapped_latents = prepare_model_latents_for_rollout(pipeline, wrapped_latents.float(), num_frames)
    base_latents = prepare_model_latents_for_rollout(pipeline, base_latents.float(), num_frames)

    if wrap_strength is None or wrap_strength <= 0:
        return base_latents.to(dtype=dtype), None

    delta = wrapped_latents - base_latents
    delta_low = lowpass_latent_delta(delta, delta_lowpass_kernel)
    callback = build_stepwise_delta_callback(
        delta_low=delta_low,
        wrap_strength=float(wrap_strength),
        guidance_steps=stepwise_guidance_steps,
    )
    return base_latents.to(dtype=dtype), callback


class TextPromptDataset(Dataset):
    def __init__(self, dataset: str, split: str = "train", filter_type: Optional[str] = None):
        self.file_path = os.path.join(dataset, f"{split}.txt")
        self.prompts: list[str] = []
        self.is_dynamic: list[bool] = []

        with open(self.file_path, "r", encoding="utf-8") as handle:
            main_prompts = [line.strip() for line in handle if line.strip()]

        dynamic_prompts: list[str] = []
        dynamic_file_path = os.path.join(dataset, "dynamic.txt")
        if os.path.exists(dynamic_file_path):
            with open(dynamic_file_path, "r", encoding="utf-8") as handle:
                dynamic_prompts = [line.strip() for line in handle if line.strip()]
            logger.info(f"Loaded {len(dynamic_prompts)} dynamic prompts from {dynamic_file_path}")

        if filter_type == "main":
            self.prompts = main_prompts
            self.is_dynamic = [False] * len(main_prompts)
        elif filter_type == "dynamic":
            self.prompts = dynamic_prompts
            self.is_dynamic = [True] * len(dynamic_prompts)
        else:
            self.prompts.extend(main_prompts)
            self.is_dynamic.extend([False] * len(main_prompts))
            self.prompts.extend(dynamic_prompts)
            self.is_dynamic.extend([True] * len(dynamic_prompts))

        self.num_main = len(main_prompts)
        self.num_dynamic = len(dynamic_prompts)

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {"prompt": self.prompts[idx], "metadata": {"is_dynamic": self.is_dynamic[idx]}}

    @staticmethod
    def collate_fn(examples):
        prompts = [example["prompt"] for example in examples]
        metadatas = [example["metadata"] for example in examples]
        return prompts, metadatas


class GenevalPromptDataset(Dataset):
    def __init__(self, dataset: str, split: str = "train"):
        self.file_path = os.path.join(dataset, f"{split}_metadata.jsonl")
        with open(self.file_path, "r", encoding="utf-8") as handle:
            self.metadatas = [json.loads(line) for line in handle if line.strip()]
            self.prompts = [item["prompt"] for item in self.metadatas]

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {"prompt": self.prompts[idx], "metadata": self.metadatas[idx]}

    @staticmethod
    def collate_fn(examples):
        prompts = [example["prompt"] for example in examples]
        metadatas = [example["metadata"] for example in examples]
        return prompts, metadatas


class DistributedKRepeatSampler(Sampler):
    """Deterministic distributed sampler yielding exact K-repeated prompts across ranks.

    Supports both:
    - `(num_replicas * batch_size) % k == 0`: every single step yields exact K copies.
    - `(num_replicas * batch_size) % k != 0` (e.g., single-GPU `batch_size=1, k=2`):
      groups `cycle_steps = k // gcd(num_replicas * batch_size, k)` consecutive steps
      into one deterministic K-repeat super-batch so every `cycle_steps` steps yields
      exact K copies per prompt with zero crashes!
    """

    def __init__(self, dataset, batch_size: int, k: int, num_replicas: int, rank: int, seed: int = 0):
        if len(dataset) == 0:
            raise ValueError("DistributedKRepeatSampler requires a non-empty dataset.")
        if batch_size <= 0 or k <= 0 or num_replicas <= 0:
            raise ValueError(
                f"batch_size ({batch_size}), k ({k}), and num_replicas ({num_replicas}) must be > 0."
            )
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.k = int(k)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)

        self.step_samples = self.num_replicas * self.batch_size
        self.cycle_steps = self.k // math.gcd(self.step_samples, self.k)
        self.total_samples = self.step_samples * self.cycle_steps
        self.m = self.total_samples // self.k
        self.epoch = 0
        self._epoch_explicitly_set = False

    def _build_cycle_batches(self, cycle_id: int) -> list[list[list[int]]]:
        g = torch.Generator()
        g.manual_seed(self.seed + cycle_id)

        dataset_len = len(self.dataset)
        if self.m <= dataset_len:
            unique_indices = torch.randperm(dataset_len, generator=g)[: self.m].tolist()
        else:
            # Sample with wrap-around when dataset is smaller than m.
            reps = (self.m + dataset_len - 1) // dataset_len
            pool = torch.cat([torch.randperm(dataset_len, generator=g) for _ in range(reps)])
            unique_indices = pool[: self.m].tolist()

        repeated = [idx for idx in unique_indices for _ in range(self.k)]
        perm = torch.randperm(len(repeated), generator=g).tolist()
        shuffled = [repeated[i] for i in perm]

        steps: list[list[list[int]]] = []
        for s in range(self.cycle_steps):
            step_offset = s * self.step_samples
            per_rank: list[list[int]] = []
            for r in range(self.num_replicas):
                start = step_offset + r * self.batch_size
                per_rank.append(shuffled[start : start + self.batch_size])
            steps.append(per_rank)
        return steps

    def __iter__(self):
        step_cursor = self.epoch
        while True:
            if self._epoch_explicitly_set:
                step_cursor = self.epoch
                self._epoch_explicitly_set = False
            cycle_id = step_cursor // self.cycle_steps
            slot_in_cycle = step_cursor % self.cycle_steps
            cycle_batches = self._build_cycle_batches(cycle_id)
            yield cycle_batches[slot_in_cycle][self.rank]
            step_cursor += 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._epoch_explicitly_set = True


def compute_text_embeddings(
    prompt,
    text_encoders,
    tokenizers,
    max_sequence_length: int,
    device: torch.device,
    model_family: str = "wan",
    prompt_cache: Optional[dict[str, torch.Tensor]] = None,
    offload: bool = False,
) -> torch.Tensor:
    prompt_list = [prompt] if isinstance(prompt, str) else [str(p) for p in prompt]

    if prompt_cache is not None and all(p in prompt_cache for p in prompt_list):
        return torch.cat([prompt_cache[p] for p in prompt_list], dim=0).to(device)

    missing_unique = (
        list(dict.fromkeys(p for p in prompt_list if p not in prompt_cache))
        if prompt_cache is not None
        else prompt_list
    )

    with torch.no_grad():
        if offload:
            for enc in text_encoders:
                if hasattr(enc, "to"):
                    enc.to(device)
        try:
            if model_family == "cogvideox":
                tokenizer = tokenizers[0]
                text_encoder = text_encoders[0]
                text_inputs = tokenizer(
                    missing_unique,
                    padding="max_length",
                    max_length=max_sequence_length,
                    truncation=True,
                    add_special_tokens=True,
                    return_tensors="pt",
                )
                outputs = text_encoder(text_inputs.input_ids.to(device))
                encoded = outputs[0] if isinstance(outputs, (tuple, list)) else outputs.last_hidden_state
                enc_dtype = getattr(text_encoder, "dtype", encoded.dtype)
                encoded = encoded.to(dtype=enc_dtype, device=device)
            else:
                encoded = encode_prompt(
                    text_encoders,
                    tokenizers,
                    missing_unique,
                    max_sequence_length=max_sequence_length,
                    device=device,
                ).to(device)
        finally:
            if offload:
                for enc in text_encoders:
                    if hasattr(enc, "to"):
                        enc.to("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if prompt_cache is not None:
            if len(prompt_cache) > 4096:
                prompt_cache.clear()
            for idx, text_key in enumerate(missing_unique):
                prompt_cache[text_key] = encoded[idx : idx + 1].detach().cpu()
            return torch.cat([prompt_cache[p] for p in prompt_list], dim=0).to(device)

        return encoded.to(device)


def calculate_zero_std_ratio(prompts, gathered_rewards) -> float:
    if len(prompts) == 0:
        return 0.0
    prompt_array = np.asarray(prompts, dtype=object)
    _, inverse_indices, counts = np.unique(
        prompt_array, return_inverse=True, return_counts=True
    )
    grouped_rewards = np.asarray(gathered_rewards[RAW_REWARD_TOTAL_KEY])[np.argsort(inverse_indices)]
    split_indices = np.cumsum(counts)[:-1]
    reward_groups = np.split(grouped_rewards, split_indices)
    prompt_std_devs = np.array([np.std(group) for group in reward_groups])
    return float(np.count_nonzero(prompt_std_devs == 0) / len(prompt_std_devs))


def build_cogvideox_image_rotary_emb(pipeline, latents: torch.Tensor, config):
    if not getattr(pipeline.transformer.config, "use_rotary_positional_embeddings", False):
        return None
    return pipeline._prepare_rotary_positional_embeddings(
        config.height,
        config.width,
        latents.size(1),
        latents.device,
    )


def compute_log_prob(transformer, pipeline, sample, j: int, embeds, negative_embeds, config, **kwargs):
    """Recompute transition log-prob under the exact same kernel used during rollout."""
    model_family = get_model_family(config)
    attention_kwargs = kwargs.get("attention_kwargs", getattr(config, "attention_kwargs", None))
    latents = sample["latents"][:, j]
    timesteps = sample["timesteps"][:, j]

    if model_family == "cogvideox":
        image_rotary_emb = build_cogvideox_image_rotary_emb(pipeline, latents, config)
        if config.train.cfg:
            latent_model_input = torch.cat([latents, latents], dim=0)
            timestep_input = torch.cat([timesteps, timesteps], dim=0)
            encoder_hidden_states = torch.cat([negative_embeds, embeds], dim=0)
            noise_pred = transformer(
                hidden_states=latent_model_input,
                timestep=timestep_input,
                encoder_hidden_states=encoder_hidden_states,
                image_rotary_emb=image_rotary_emb,
                attention_kwargs=attention_kwargs,
                return_dict=False,
            )[0]
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + config.sample.guidance_scale * (
                noise_pred_text - noise_pred_uncond
            )
        else:
            noise_pred = transformer(
                hidden_states=latents,
                timestep=timesteps,
                encoder_hidden_states=embeds,
                image_rotary_emb=image_rotary_emb,
                attention_kwargs=attention_kwargs,
                return_dict=False,
            )[0]

        prev_sample, log_prob, prev_sample_mean, std_dev_t = cogvideox_ddim_step_with_logprob(
            pipeline.scheduler,
            noise_pred.float(),
            timesteps,
            latents.float(),
            noise_level=config.sample.noise_level,
            prev_sample=sample["next_latents"][:, j].float(),
            deterministic=False,
        )
        return prev_sample, log_prob, prev_sample_mean, std_dev_t, torch.ones_like(std_dev_t)

    # Wan Flow-SDE path
    if config.train.cfg:
        noise_pred_text = transformer(
            hidden_states=latents,
            timestep=timesteps,
            encoder_hidden_states=embeds,
            attention_kwargs=attention_kwargs,
            return_dict=False,
        )[0]
        uncond_ctx = (
            torch.no_grad()
            if getattr(config.train, "cfg_uncond_no_grad", False)
            else contextlib.nullcontext()
        )
        with uncond_ctx:
            noise_pred_uncond = transformer(
                hidden_states=latents,
                timestep=timesteps,
                encoder_hidden_states=negative_embeds,
                attention_kwargs=attention_kwargs,
                return_dict=False,
            )[0]
        noise_pred = noise_pred_uncond + config.sample.guidance_scale * (
            noise_pred_text - noise_pred_uncond
        )
    else:
        noise_pred = transformer(
            hidden_states=latents,
            timestep=timesteps,
            encoder_hidden_states=embeds,
            attention_kwargs=attention_kwargs,
            return_dict=False,
        )[0]

    prev_sample, log_prob, prev_sample_mean, std_dev_t, sqrt_neg_dt = sde_step_with_logprob(
        pipeline.scheduler,
        noise_pred.float(),
        timesteps,
        latents.float(),
        noise_level=config.sample.noise_level,
        prev_sample=sample["next_latents"][:, j].float(),
        deterministic=False,
        return_dt_and_std_dev_t=True,
    )
    return prev_sample, log_prob, prev_sample_mean, std_dev_t, sqrt_neg_dt


def rollout_with_logprob(
    pipeline,
    prompt_embeds,
    negative_prompt_embeds,
    latents,
    latent_callback,
    config,
    num_inference_steps: int,
    save_noise_vis: bool = False,
    noise_vis_base: Optional[str] = None,
    deterministic: bool = False,
    sde_step_indices: Optional[list[int]] = None,
):
    noise_level = 0.0 if deterministic else float(config.sample.noise_level)
    kl_reward = 0.0 if deterministic else float(getattr(config.sample, "kl_reward", 0.0))

    if is_cogvideox_pipeline(pipeline):
        return cogvideox_pipeline_with_logprob(
            pipeline,
            latents=latents,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            num_inference_steps=num_inference_steps,
            guidance_scale=config.sample.guidance_scale,
            output_type="pt",
            return_dict=False,
            num_frames=config.frames,
            height=config.height,
            width=config.width,
            noise_level=noise_level,
            deterministic=deterministic,
            kl_reward=kl_reward,
            callback_on_step_end=latent_callback,
            callback_on_step_end_tensor_inputs=["latents"],
            max_sequence_length=get_text_max_length(config),
        )

    return wan_pipeline_with_logprob(
        pipeline,
        latents=latents,
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
        num_inference_steps=num_inference_steps,
        guidance_scale=config.sample.guidance_scale,
        output_type="pt",
        return_dict=False,
        num_frames=config.frames,
        height=config.height,
        width=config.width,
        noise_level=noise_level,
        deterministic=deterministic,
        sde_step_indices=None if deterministic else sde_step_indices,
        kl_reward=kl_reward,
        save_latents_vis=save_noise_vis,
        vis_output_dir=os.path.join(noise_vis_base, "prepared_latents") if noise_vis_base else None,
        callback_on_step_end=latent_callback,
        callback_on_step_end_tensor_inputs=["latents"],
        max_sequence_length=get_text_max_length(config),
    )


def _select_sde_window(config, epoch: int, model_family: str) -> Optional[list[int]]:
    """Select synchronized contiguous MixGRPO SDE step indices for the current epoch."""
    sde_window_size = int(getattr(config.sample, "sde_window_size", 0) or 0)
    if sde_window_size <= 0 or model_family != "wan":
        return None
    num_steps = int(config.sample.num_steps)
    win = min(sde_window_size, num_steps)
    raw_range = getattr(config.sample, "sde_window_range", (0, 0)) or (0, 0)
    lo, hi = int(raw_range[0]), int(raw_range[1])
    if hi <= lo:
        lo, hi = 0, num_steps
    lo = max(0, min(lo, num_steps - win))
    hi = max(lo + win, min(hi, num_steps))
    rng = random.Random(int(config.seed) + 10007 * int(epoch))
    start = rng.randint(lo, hi - win)
    return list(range(start, start + win))


def _atomic_copy_dir(src_dir: str, dst_dir: str) -> None:
    os.makedirs(dst_dir, exist_ok=True)
    for root, _dirs, files in os.walk(src_dir):
        rel = os.path.relpath(root, src_dir)
        dst_subdir = dst_dir if rel == "." else os.path.join(dst_dir, rel)
        os.makedirs(dst_subdir, exist_ok=True)
        for fname in files:
            dst_file = os.path.join(dst_subdir, fname)
            if os.path.exists(dst_file):
                os.remove(dst_file)
            shutil.copyfile(os.path.join(root, fname), dst_file)


def export_lora_bundle(
    dst_dir: str,
    transformer,
    accelerator: Accelerator,
    ema: Optional[EMAModuleWrapper],
    transformer_trainable_parameters,
    config,
    metrics: Optional[dict[str, Any]] = None,
) -> None:
    """Export standalone EMA (or online) LoRA weights + optional metrics atomically."""
    if not accelerator.is_main_process:
        return
    unwrapped = unwrap_model(transformer, accelerator)
    with tempfile.TemporaryDirectory() as tmp_dir:
        def _save_here(target: str) -> None:
            os.makedirs(target, exist_ok=True)
            if hasattr(unwrapped, "save_pretrained"):
                unwrapped.save_pretrained(target)
            else:
                torch.save(unwrapped.state_dict(), os.path.join(target, "model.pt"))

        if config.train.ema and ema is not None:
            ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)
            try:
                _save_here(tmp_dir)
            finally:
                ema.copy_temp_to(transformer_trainable_parameters)
        else:
            _save_here(tmp_dir)

        if metrics is not None:
            with open(os.path.join(tmp_dir, "metrics.json"), "w", encoding="utf-8") as fh:
                json.dump(metrics, fh, indent=2)

        _atomic_copy_dir(tmp_dir, dst_dir)


def unwrap_model(model, accelerator: Accelerator):
    model = accelerator.unwrap_model(model)
    model = model._orig_mod if is_compiled_module(model) else model
    return model


def _disable_adapter_ctx(transformer, accelerator: Accelerator):
    unwrapped = unwrap_model(transformer, accelerator)
    if hasattr(unwrapped, "disable_adapter"):
        return unwrapped.disable_adapter()
    return contextlib.nullcontext()


def _parse_checkpoint_step(dirname: str) -> Optional[int]:
    match = re.match(r"^checkpoint[-_](\d+)$", dirname)
    return int(match.group(1)) if match else None


def resolve_resume_checkpoint(resume_from: str) -> str:
    """Resolve a checkpoint directory from either a direct checkpoint path or parent directory."""
    path = os.path.normpath(os.path.expanduser(resume_from))
    if not os.path.exists(path):
        raise ValueError(f"Resume path does not exist: {path}")

    if _parse_checkpoint_step(os.path.basename(path)) is not None:
        return path

    search_dirs = [os.path.join(path, "checkpoints"), path]
    for search_dir in search_dirs:
        if not os.path.isdir(search_dir):
            continue
        candidates = []
        for entry in os.listdir(search_dir):
            step = _parse_checkpoint_step(entry)
            if step is not None:
                candidates.append((step, os.path.join(search_dir, entry)))
        if candidates:
            candidates.sort(key=lambda item: item[0])
            return candidates[-1][1]

    raise ValueError(f"No checkpoints (checkpoint-<step>) found in {path}")


def _prune_old_checkpoints(checkpoints_root: str, limit: int) -> None:
    if limit is None or limit <= 0 or not os.path.isdir(checkpoints_root):
        return
    entries = []
    for name in os.listdir(checkpoints_root):
        step = _parse_checkpoint_step(name)
        if step is not None:
            entries.append((step, os.path.join(checkpoints_root, name)))
    entries.sort(key=lambda item: item[0])
    while len(entries) > limit:
        _, old_dir = entries.pop(0)
        shutil.rmtree(old_dir, ignore_errors=True)


def save_ckpt(
    save_dir: str,
    transformer,
    optimizer,
    global_step: int,
    epoch: int,
    accelerator: Accelerator,
    ema: Optional[EMAModuleWrapper],
    transformer_trainable_parameters,
    config,
    best_eval_reward: Optional[float] = None,
) -> str:
    """Save LoRA weights (EMA-swapped for inference), online resume state, EMA, and metadata."""
    checkpoints_root = os.path.join(save_dir, "checkpoints")
    save_root = os.path.join(checkpoints_root, f"checkpoint-{global_step}")
    save_root_lora = os.path.join(save_root, "lora")
    save_root_lora_online = os.path.join(save_root, "lora_online")
    save_root_accel = os.path.join(save_root, "accelerator_state")

    if accelerator.is_main_process:
        os.makedirs(save_root_lora, exist_ok=True)
    accelerator.wait_for_everyone()

    if not config.use_lora:
        if accelerator.is_main_process:
            os.makedirs(save_root_accel, exist_ok=True)
        accelerator.wait_for_everyone()
        accelerator.save_state(save_root_accel)

    if accelerator.is_main_process:
        unwrapped = unwrap_model(transformer, accelerator)

        def _save_weights(dst_dir: str) -> None:
            os.makedirs(dst_dir, exist_ok=True)
            if hasattr(unwrapped, "save_pretrained"):
                unwrapped.save_pretrained(dst_dir)
            else:
                torch.save(unwrapped.state_dict(), os.path.join(dst_dir, "model.pt"))

        # Stage checkpoint files on local disk first so seek-based writers (torch.save / safetensors)
        # work cleanly even when save_dir resides on append-only or FUSE-backed filesystems.
        with tempfile.TemporaryDirectory() as tmp_ckpt_dir:
            tmp_lora = os.path.join(tmp_ckpt_dir, "lora")
            tmp_lora_online = os.path.join(tmp_ckpt_dir, "lora_online")

            if config.train.ema and ema is not None:
                # Save online weights for exact training resume, and EMA weights in `lora/` for inference.
                if config.use_lora:
                    _save_weights(tmp_lora_online)
                ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)
                try:
                    _save_weights(tmp_lora)
                finally:
                    ema.copy_temp_to(transformer_trainable_parameters)
                torch.save(ema.state_dict(), os.path.join(tmp_ckpt_dir, "ema.pt"))
            else:
                _save_weights(tmp_lora)

            if config.use_lora and optimizer is not None:
                raw_opt = getattr(optimizer, "optimizer", optimizer)
                torch.save(raw_opt.state_dict(), os.path.join(tmp_ckpt_dir, "optimizer.pt"))

            trainer_state: dict[str, Any] = {"epoch": int(epoch), "global_step": int(global_step)}
            if best_eval_reward is not None and math.isfinite(best_eval_reward):
                trainer_state["best_eval_reward"] = float(best_eval_reward)
            with open(os.path.join(tmp_ckpt_dir, "trainer_state.json"), "w", encoding="utf-8") as handle:
                json.dump(trainer_state, handle, indent=2)

            _atomic_copy_dir(tmp_ckpt_dir, save_root)

        _prune_old_checkpoints(checkpoints_root, getattr(config, "num_checkpoint_limit", 5))

    accelerator.wait_for_everyone()
    return save_root


def load_ckpt(
    ckpt_dir: str,
    transformer,
    optimizer,
    accelerator: Accelerator,
    ema: Optional[EMAModuleWrapper],
    config,
) -> tuple[int, int]:
    """Restore training state from a checkpoint directory; returns (first_epoch, global_step)."""
    resolved = resolve_resume_checkpoint(ckpt_dir)
    accel_dir = os.path.join(resolved, "accelerator_state")
    online_lora_dir = os.path.join(resolved, "lora_online")
    infer_lora_dir = os.path.join(resolved, "lora")

    if not config.use_lora and os.path.isdir(accel_dir):
        accelerator.load_state(accel_dir)
    else:
        weight_dir = online_lora_dir if os.path.isdir(online_lora_dir) else infer_lora_dir
        unwrapped = unwrap_model(transformer, accelerator)
        if os.path.isdir(weight_dir):
            if hasattr(unwrapped, "load_adapter"):
                from peft import set_peft_model_state_dict
                from peft.utils import load_peft_weights

                adapters_weights = load_peft_weights(weight_dir, device=str(accelerator.device))
                set_peft_model_state_dict(unwrapped, adapters_weights, adapter_name="default")
            elif os.path.isfile(os.path.join(weight_dir, "model.pt")):
                unwrapped.load_state_dict(
                    torch.load(os.path.join(weight_dir, "model.pt"), map_location=accelerator.device)
                )

        opt_path = os.path.join(resolved, "optimizer.pt")
        if optimizer is not None and os.path.isfile(opt_path):
            raw_opt = getattr(optimizer, "optimizer", optimizer)
            raw_opt.load_state_dict(torch.load(opt_path, map_location=accelerator.device))

    ema_path = os.path.join(resolved, "ema.pt")
    if config.train.ema and ema is not None and os.path.isfile(ema_path):
        ema.load_state_dict(torch.load(ema_path, map_location=accelerator.device))

    state_path = os.path.join(resolved, "trainer_state.json")
    if os.path.isfile(state_path):
        with open(state_path, "r", encoding="utf-8") as handle:
            state = json.load(handle)
        first_epoch = int(state.get("epoch", 0)) + 1
        global_step = int(state.get("global_step", 0))
    else:
        step = _parse_checkpoint_step(os.path.basename(resolved)) or 0
        first_epoch = 0
        global_step = step

    logger.info(f"Resumed checkpoint {resolved} -> first_epoch={first_epoch}, global_step={global_step}")
    return first_epoch, global_step


def evaluate(
    pipeline,
    test_dataloader,
    text_encoders,
    tokenizers,
    config,
    accelerator: Accelerator,
    global_step: int,
    reward_fn,
    executor,
    autocast,
    ema: Optional[EMAModuleWrapper],
    transformer_trainable_parameters,
    prompt_cache: Optional[dict[str, torch.Tensor]] = None,
) -> dict[str, np.ndarray]:
    if config.train.ema and ema is not None:
        ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)

    # Paired Common Random Numbers: fix eval RNG across checkpoints and restore training RNG afterwards.
    cpu_rng_state = torch.random.get_rng_state()
    cuda_rng_state = (
        torch.cuda.get_rng_state(accelerator.device)
        if torch.cuda.is_available() and accelerator.device.type == "cuda"
        else None
    )
    eval_seed = int(config.seed) + 100000 + int(accelerator.process_index) * 1009
    torch.manual_seed(eval_seed)
    if cuda_rng_state is not None:
        torch.cuda.manual_seed(eval_seed)

    try:
        text_max_length = get_text_max_length(config)
        model_family = get_model_family(config)
        offload_te = bool(getattr(config, "offload_text_encoder", False))
        neg_prompt_embed = compute_text_embeddings(
            [""],
            text_encoders,
            tokenizers,
            max_sequence_length=text_max_length,
            device=accelerator.device,
            model_family=model_family,
            prompt_cache=prompt_cache,
            offload=offload_te,
        )
        base_neg_prompt_embeds = neg_prompt_embed.repeat(config.sample.test_batch_size, 1, 1)

        all_rewards: dict[str, list[np.ndarray]] = defaultdict(list)
        eval_trajectory_entries: list[dict[str, Any]] = []
        last_videos = None
        last_prompts = None
        last_rewards = None

        max_eval_batches = int(getattr(config.sample, "max_eval_batches", 0) or 0)
        for eval_batch_idx, test_batch in enumerate(
            tqdm(
                test_dataloader,
                desc="Eval",
                disable=not accelerator.is_local_main_process,
                position=0,
            )
        ):
            if max_eval_batches > 0 and eval_batch_idx >= max_eval_batches:
                break
            prompts, prompt_metadata = test_batch
            prompt_embeds = compute_text_embeddings(
                prompts,
                text_encoders,
                tokenizers,
                max_sequence_length=text_max_length,
                device=accelerator.device,
                model_family=model_family,
                prompt_cache=prompt_cache,
                offload=offload_te,
            )
            batch_neg_embeds = (
                base_neg_prompt_embeds[: len(prompt_embeds)]
                if len(prompt_embeds) <= len(base_neg_prompt_embeds)
                else neg_prompt_embed.repeat(len(prompt_embeds), 1, 1)
            )

            eval_prompts = (
                remove_camera_keywords_from_prompts(prompts)
                if getattr(config.sample, "remove_camera_keywords", False)
                else prompts
            )

            force_camera_movement = getattr(config.sample, "force_camera_movement", None) or None
            frames_per_trajectory = int(config.frames)
            camera_trajectories, detected_movements_batch, _, _ = get_camera_trajectories_for_batch(
                eval_prompts,
                batch_size=len(prompts),
                frames_per_trajectory=frames_per_trajectory,
                force_camera_movement=force_camera_movement,
            )
            prompt_metadata = add_camera_trajectory_metadata(prompt_metadata, camera_trajectories)

            save_noise_vis = getattr(config.sample, "save_noise_vis", False) and accelerator.is_main_process
            noise_vis_base = (
                os.path.join(config.save_dir, "noise_vis", f"eval_step_{global_step}")
                if save_noise_vis
                else None
            )

            inference_dtype = (
                torch.float16
                if accelerator.mixed_precision == "fp16"
                else torch.bfloat16
                if accelerator.mixed_precision == "bf16"
                else torch.float32
            )

            latents, latent_callback = prepare_rollout_latents_and_callback(
                pipeline=pipeline,
                prompt=eval_prompts,
                batch_size=prompt_embeds.shape[0],
                num_channels_latents=pipeline.transformer.config.in_channels,
                height=config.height,
                width=config.width,
                num_frames=config.frames,
                dtype=inference_dtype,
                device=accelerator.device,
                vae_scale_factor_temporal=pipeline.vae_scale_factor_temporal,
                frames_per_trajectory=frames_per_trajectory,
                force_camera_movement=force_camera_movement,
                noise_wrap_compute_dtype=getattr(config.sample, "noise_wrap_compute_dtype", "fp32"),
                noise_downtemp_interp=getattr(config.sample, "noise_downtemp_interp", "nearest"),
                noise_downspatial_mode=getattr(config.sample, "noise_downspatial_mode", "resize_noise"),
                noise_degradation=getattr(config.sample, "noise_degradation", 0.35),
                noise_wrap_flow_scale=getattr(config.sample, "noise_wrap_flow_scale", 16),
                wrap_strength=getattr(config.sample, "wrap_strength", None),
                wrap_injection_mode=getattr(config.sample, "wrap_injection_mode", "stepwise_delta"),
                delta_lowpass_kernel=getattr(config.sample, "delta_lowpass_kernel", 9),
                stepwise_guidance_steps=getattr(config.sample, "stepwise_guidance_steps", 8),
                camera_trajectories=camera_trajectories,
                detected_movements_batch=detected_movements_batch,
                debug_precompress_vis_dir=(
                    os.path.join(noise_vis_base, "precompress") if noise_vis_base else None
                ),
            )

            with autocast():
                with torch.no_grad():
                    videos, _, _, _ = rollout_with_logprob(
                        pipeline,
                        prompt_embeds=prompt_embeds,
                        negative_prompt_embeds=batch_neg_embeds,
                        latents=latents,
                        latent_callback=latent_callback,
                        config=config,
                        num_inference_steps=config.sample.eval_num_steps,
                        deterministic=getattr(config.sample, "deterministic_eval", True),
                        save_noise_vis=save_noise_vis,
                        noise_vis_base=noise_vis_base,
                    )

            future = executor.submit(reward_fn, videos, prompts, prompt_metadata, only_strict=False)
            time.sleep(0)
            rewards, reward_metadata = future.result()

            if accelerator.is_main_process and getattr(config.sample, "save_eval_videos", False):
                try:
                    eval_vid_root = os.path.join(config.save_dir, "eval_videos", f"step_{global_step}")
                    os.makedirs(eval_vid_root, exist_ok=True)
                    with tempfile.TemporaryDirectory() as tmp_eval_dir:
                        for b in range(videos.shape[0]):
                            vid_np = videos[b].float().cpu().numpy().transpose(0, 2, 3, 1)
                            frames = [(np.clip(f, 0.0, 1.0) * 255).astype(np.uint8) for f in vid_np]
                            local_mp4 = os.path.join(tmp_eval_dir, f"batch_{eval_batch_idx}_vid_{b}.mp4")
                            imageio.mimsave(
                                local_mp4, frames, fps=8, codec="libx264", format="FFMPEG"
                            )
                            dst_mp4 = os.path.join(eval_vid_root, f"batch_{eval_batch_idx}_vid_{b}.mp4")
                            if os.path.exists(dst_mp4):
                                os.remove(dst_mp4)
                            shutil.copyfile(local_mp4, dst_mp4)
                except Exception as exc:
                    logger.warning(f"Failed to save eval videos: {exc}")

            last_videos = videos
            last_prompts = prompts
            last_rewards = rewards

            if accelerator.is_main_process and isinstance(reward_metadata, dict):
                for idx, path in enumerate(reward_metadata.get(TRAJECTORY_COMPARISON_PATHS_KEY, [])):
                    if not path or not os.path.exists(path):
                        continue
                    prompt = prompts[idx] if idx < len(prompts) else ""
                    reward_val = (
                        rewards[REWARD_TOTAL_KEY][idx]
                        if REWARD_TOTAL_KEY in rewards and idx < len(rewards[REWARD_TOTAL_KEY])
                        else None
                    )
                    eval_trajectory_entries.append(
                        {
                            "path": path,
                            "prompt": prompt,
                            "reward": float(reward_val) if reward_val is not None else None,
                        }
                    )

            for key, value in rewards.items():
                rewards_gather = accelerator.gather(
                    torch.as_tensor(value, device=accelerator.device, dtype=torch.float32)
                ).cpu().numpy()
                all_rewards[key].append(rewards_gather)

        if last_videos is None:
            logger.warning("Evaluation dataloader yielded zero batches; skipping eval logging.")
            return {}

        gathered_all_rewards = {key: np.concatenate(val) for key, val in all_rewards.items()}

        # Gather media payloads collectively on ALL ranks to prevent multi-GPU NCCL deadlocks.
        log_media = _wandb_enabled(config)
        last_batch_videos_gather = None
        last_batch_prompts_gather = None
        last_batch_rewards_gather = None
        if log_media:
            last_batch_videos_gather = (
                accelerator.gather(torch.as_tensor(last_videos, device=accelerator.device))
                .float()
                .cpu()
                .numpy()
            )
            last_batch_prompt_ids = tokenizers[0](
                last_prompts,
                padding="max_length",
                max_length=text_max_length,
                truncation=True,
                return_tensors="pt",
            ).input_ids.to(accelerator.device)
            last_batch_prompt_ids_gather = accelerator.gather(last_batch_prompt_ids).cpu().numpy()
            last_batch_prompts_gather = pipeline.tokenizer.batch_decode(
                last_batch_prompt_ids_gather, skip_special_tokens=True
            )
            last_batch_rewards_gather = {
                key: accelerator.gather(
                    torch.as_tensor(val, device=accelerator.device, dtype=torch.float32)
                ).cpu().numpy()
                for key, val in last_rewards.items()
            }

        if accelerator.is_main_process:
            eval_payload: dict[str, Any] = {
                f"eval_reward_{key}": float(np.mean(val[val != -10]))
                for key, val in gathered_all_rewards.items()
                if np.any(val != -10)
            }
            if log_media and _wandb_enabled(config, accelerator):
                with tempfile.TemporaryDirectory() as tmpdir:
                    num_samples = min(15, len(last_batch_videos_gather))
                    for idx in range(num_samples):
                        video = last_batch_videos_gather[idx].transpose(0, 2, 3, 1)
                        frames = [(np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8) for frame in video]
                        imageio.mimsave(
                            os.path.join(tmpdir, f"{idx}.mp4"), frames, fps=8, codec="libx264", format="FFMPEG"
                        )
                    eval_payload["eval_images"] = [
                        wandb.Video(
                            os.path.join(tmpdir, f"{idx}.mp4"),
                            caption=f"{last_batch_prompts_gather[idx]:.1000} | "
                            + " | ".join(
                                f"{k}: {last_batch_rewards_gather[k][idx]:.2f}"
                                for k in last_batch_rewards_gather
                                if last_batch_rewards_gather[k][idx] != -10
                            ),
                            format="mp4",
                            fps=8,
                        )
                        for idx in range(num_samples)
                    ]
                    if eval_trajectory_entries:
                        eval_payload["eval_trajectory"] = [
                            wandb.Image(
                                item["path"],
                                caption=(
                                    f"{item['prompt']:.200} | total: {item['reward']:.2f}"
                                    if item["reward"] is not None
                                    else item["prompt"][:200]
                                ),
                            )
                            for item in eval_trajectory_entries[: min(8, len(eval_trajectory_entries))]
                        ]
                    _safe_log(accelerator, eval_payload, step=global_step, save_dir=config.save_dir)
            else:
                _safe_log(accelerator, eval_payload, step=global_step, save_dir=config.save_dir)

        return gathered_all_rewards
    finally:
        torch.random.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state(cuda_rng_state, accelerator.device)
        if config.train.ema and ema is not None:
            ema.copy_temp_to(transformer_trainable_parameters)


def run_training(
    config,
    *,
    pipeline: Optional[Any] = None,
    reward_fn: Optional[Any] = None,
    eval_reward_fn: Optional[Any] = None,
    lora_target_modules: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Run the World-R1 training loop. Accepts injected `pipeline`/`reward_fn` for tests."""
    unique_id = datetime.datetime.now().strftime("%Y.%m.%d_%H.%M.%S")
    if not config.run_name:
        config.run_name = unique_id
    elif not getattr(config, "_run_name_finalized", False):
        config.run_name = f"{config.run_name}_{unique_id}"

    if not config.save_dir:
        config.save_dir = os.path.join(config.logdir, config.run_name)

    model_family = get_model_family(config)
    sde_window_size = int(getattr(config.sample, "sde_window_size", 0) or 0)
    if sde_window_size > 0 and model_family == "wan":
        num_train_timesteps = min(sde_window_size, int(config.sample.num_steps))
    else:
        num_train_timesteps = max(1, int(round(config.sample.num_steps * config.train.timestep_fraction)))
    train_timesteps = list(range(num_train_timesteps))
    gradient_accumulation_steps = int(config.train.gradient_accumulation_steps) * num_train_timesteps

    accelerator_config = ProjectConfiguration(
        project_dir=os.path.join(config.logdir, config.run_name),
        automatic_checkpoint_naming=False,
        total_limit=config.num_checkpoint_limit,
    )

    use_wandb = _wandb_enabled(config)
    accelerator = Accelerator(
        log_with="wandb" if use_wandb else None,
        mixed_precision=config.mixed_precision,
        project_config=accelerator_config,
        gradient_accumulation_steps=gradient_accumulation_steps,
    )

    if use_wandb and accelerator.is_main_process:
        wandb_project_name = os.getenv("WANDB_PROJECT", "world-r1")
        accelerator.init_trackers(
            project_name=wandb_project_name,
            config=config.to_dict(),
            init_kwargs={"wandb": {"name": config.run_name}},
        )

    logger.info(f"\n{config}")
    set_seed(config.seed, device_specific=True)

    if pipeline is None:
        if model_family == "cogvideox":
            pipeline = CogVideoXPipeline.from_pretrained(config.pretrained.model)
            pipeline.scheduler = CogVideoXDDIMScheduler.from_config(pipeline.scheduler.config)
        else:
            if WanPipeline is None:
                raise ImportError(
                    "WanPipeline is not available in the installed `diffusers` version. "
                    "Upgrade with `pip install 'diffusers>=0.33.0'`."
                )
            pipeline = WanPipeline.from_pretrained(config.pretrained.model)

    pipeline.vae.requires_grad_(False)
    pipeline.text_encoder.requires_grad_(False)
    pipeline.transformer.requires_grad_(not config.use_lora)

    text_encoders = [pipeline.text_encoder]
    tokenizers = [pipeline.tokenizer]

    if hasattr(pipeline, "safety_checker"):
        pipeline.safety_checker = None
    if hasattr(pipeline, "set_progress_bar_config"):
        pipeline.set_progress_bar_config(
            position=1,
            disable=not accelerator.is_local_main_process,
            leave=False,
            desc="Timestep",
            dynamic_ncols=True,
        )

    inference_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        inference_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        inference_dtype = torch.bfloat16

    if model_family == "cogvideox":
        if hasattr(pipeline.vae, "enable_tiling"):
            pipeline.vae.enable_tiling()
        if hasattr(pipeline.vae, "enable_slicing"):
            pipeline.vae.enable_slicing()
        pipeline.vae.to(accelerator.device, dtype=inference_dtype)
    else:
        pipeline.vae.to(accelerator.device, dtype=torch.float32)
    offload_te = bool(getattr(config, "offload_text_encoder", False))
    pipeline.text_encoder.to("cpu" if offload_te else accelerator.device, dtype=inference_dtype)
    if config.use_lora and inference_dtype != torch.float32:
        # Keep frozen base transformer weights in BF16/FP16 for ~2.8x faster TensorCores & 50% less VRAM.
        pipeline.transformer.to(accelerator.device, dtype=inference_dtype)
    else:
        pipeline.transformer.to(accelerator.device)

    if config.use_lora and not isinstance(pipeline.transformer, PeftModel):
        if lora_target_modules is not None:
            target_modules = lora_target_modules
        elif model_family == "cogvideox":
            target_modules = ["to_k", "to_out.0", "to_q", "to_v"]
        else:
            target_modules = [
                "add_k_proj",
                "add_q_proj",
                "add_v_proj",
                "to_add_out",
                "to_k",
                "to_out.0",
                "to_q",
                "to_v",
            ]
        transformer_lora_config = LoraConfig(
            r=32,
            lora_alpha=64,
            init_lora_weights="gaussian",
            target_modules=target_modules,
        )
        if config.train.lora_path:
            pipeline.transformer = PeftModel.from_pretrained(
                pipeline.transformer, config.train.lora_path, is_trainable=True
            )
            pipeline.transformer.set_adapter("default")
        else:
            pipeline.transformer = get_peft_model(pipeline.transformer, transformer_lora_config)

    if config.use_lora and inference_dtype != torch.float32:
        # Keep trainable LoRA weights in FP32 for stable AdamW updates.
        for param in pipeline.transformer.parameters():
            if param.requires_grad:
                param.data = param.data.float()

    transformer = pipeline.transformer
    if getattr(config.train, "gradient_checkpointing", True) and hasattr(
        transformer, "enable_gradient_checkpointing"
    ):
        transformer.enable_gradient_checkpointing()
    transformer_trainable_parameters = [p for p in transformer.parameters() if p.requires_grad]
    ema = (
        EMAModuleWrapper(
            transformer_trainable_parameters,
            decay=float(getattr(config.train, "ema_decay", 0.9)),
            update_step_interval=int(getattr(config.train, "ema_update_interval", 8)),
            device=accelerator.device,
        )
        if config.train.ema
        else None
    )

    if config.allow_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    if config.train.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError as exc:
            raise ImportError(
                "Please install bitsandbytes to use 8-bit Adam (`pip install bitsandbytes`)."
            ) from exc
        optimizer_cls = bnb.optim.AdamW8bit
    else:
        optimizer_cls = torch.optim.AdamW

    optimizer = optimizer_cls(
        transformer_trainable_parameters,
        lr=config.train.learning_rate,
        betas=(config.train.adam_beta1, config.train.adam_beta2),
        weight_decay=config.train.adam_weight_decay,
        eps=config.train.adam_epsilon,
    )

    skip_3d = getattr(config.dynamic_training, "skip_3d_rewards", None)
    if reward_fn is None:
        reward_fn = flow_grpo.rewards.multi_score(
            accelerator.device, config.reward_fn, skip_3d_rewards=skip_3d
        )
    if eval_reward_fn is None:
        eval_reward_fn = flow_grpo.rewards.multi_score(
            accelerator.device, config.reward_fn, skip_3d_rewards=skip_3d
        )

    train_dataloader_dynamic = None
    train_sampler_main = None
    train_sampler_dynamic = None

    if config.prompt_fn == "general_ocr":
        train_dataset = TextPromptDataset(config.dataset, "train")
        test_dataset = TextPromptDataset(config.dataset, "test")

        # Use num_workers=0 so DistributedKRepeatSampler.set_epoch() is immediately
        # observed without worker prefetch staleness (eliminates the old epoch < 2 bug).
        train_sampler = DistributedKRepeatSampler(
            dataset=train_dataset,
            batch_size=config.sample.train_batch_size,
            k=config.sample.num_image_per_prompt,
            num_replicas=accelerator.num_processes,
            rank=accelerator.process_index,
            seed=config.seed,
        )
        train_dataloader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=0,
            collate_fn=TextPromptDataset.collate_fn,
        )

        if config.dynamic_training.enabled and train_dataset.num_dynamic > 0:
            train_dataset_main = TextPromptDataset(config.dataset, "train", filter_type="main")
            train_dataset_dynamic = TextPromptDataset(config.dataset, "train", filter_type="dynamic")

            train_sampler_main = DistributedKRepeatSampler(
                dataset=train_dataset_main,
                batch_size=config.sample.train_batch_size,
                k=config.sample.num_image_per_prompt,
                num_replicas=accelerator.num_processes,
                rank=accelerator.process_index,
                seed=config.seed,
            )
            train_sampler_dynamic = DistributedKRepeatSampler(
                dataset=train_dataset_dynamic,
                batch_size=config.sample.train_batch_size,
                k=config.sample.num_image_per_prompt,
                num_replicas=accelerator.num_processes,
                rank=accelerator.process_index,
                seed=config.seed + 1,
            )

            train_dataloader = DataLoader(
                train_dataset_main,
                batch_sampler=train_sampler_main,
                num_workers=0,
                collate_fn=TextPromptDataset.collate_fn,
            )
            train_dataloader_dynamic = DataLoader(
                train_dataset_dynamic,
                batch_sampler=train_sampler_dynamic,
                num_workers=0,
                collate_fn=TextPromptDataset.collate_fn,
            )
            train_sampler = train_sampler_main

        test_dataloader = DataLoader(
            test_dataset,
            batch_size=config.sample.test_batch_size,
            collate_fn=TextPromptDataset.collate_fn,
            shuffle=False,
            num_workers=0,
        )
    elif config.prompt_fn == "geneval":
        train_dataset = GenevalPromptDataset(config.dataset, "train")
        test_dataset = GenevalPromptDataset(config.dataset, "test")
        train_sampler = DistributedKRepeatSampler(
            dataset=train_dataset,
            batch_size=config.sample.train_batch_size,
            k=config.sample.num_image_per_prompt,
            num_replicas=accelerator.num_processes,
            rank=accelerator.process_index,
            seed=config.seed,
        )
        train_dataloader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=0,
            collate_fn=GenevalPromptDataset.collate_fn,
        )
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=config.sample.test_batch_size,
            collate_fn=GenevalPromptDataset.collate_fn,
            shuffle=False,
            num_workers=0,
        )
    else:
        raise NotImplementedError(f"Unsupported prompt_fn: {config.prompt_fn!r}")

    prompt_cache: Optional[dict[str, torch.Tensor]] = {} if offload_te else None
    neg_prompt_embed = compute_text_embeddings(
        [""],
        text_encoders,
        tokenizers,
        max_sequence_length=get_text_max_length(config),
        device=accelerator.device,
        model_family=model_family,
        prompt_cache=prompt_cache,
        offload=offload_te,
    )
    sample_neg_prompt_embeds = neg_prompt_embed.repeat(config.sample.train_batch_size, 1, 1)

    if config.sample.num_image_per_prompt * config.sample.sample_time_per_prompt == 1:
        config.per_prompt_stat_tracking = False
    stat_tracker = PerPromptStatTracker(config.sample.global_std) if config.per_prompt_stat_tracking else None

    # Always enable accelerator.autocast so BF16/FP16 base weights + FP32 LoRA run on TensorCores.
    autocast = accelerator.autocast

    # Do NOT wrap train_dataloader / train_dataloader_dynamic with accelerator.prepare():
    # DistributedKRepeatSampler already shards across ranks, and Accelerate's DataLoaderShard
    # prefetches 1 batch ahead, which desynchronizes set_epoch() by 1 step and breaks exact
    # K-repeat grouping across epoch boundaries. Only test_dataloader needs Accelerate sharding.
    transformer, optimizer, test_dataloader = accelerator.prepare(
        transformer, optimizer, test_dataloader
    )

    # Keep pipeline.transformer referencing the unwrapped module for rollout while
    # training forwards go through the DDP/Accelerate-wrapped `transformer`.
    pipeline.transformer = unwrap_model(transformer, accelerator)

    executor = futures.ThreadPoolExecutor(max_workers=8)

    best_eval_reward = float("-inf")
    resume_target = config.resume_from
    if isinstance(resume_target, str) and resume_target.strip().lower() == "auto":
        try:
            resume_target = resolve_resume_checkpoint(config.save_dir)
            logger.info(f"Auto-resume found existing checkpoint: {resume_target}")
        except ValueError:
            resume_target = None

    if resume_target:
        first_epoch, global_step = load_ckpt(
            resume_target, transformer, optimizer, accelerator, ema, config
        )
        state_file = os.path.join(resolve_resume_checkpoint(resume_target), "trainer_state.json")
        if os.path.isfile(state_file):
            with open(state_file, "r", encoding="utf-8") as fh:
                saved_state = json.load(fh)
            if "best_eval_reward" in saved_state:
                best_eval_reward = float(saved_state["best_eval_reward"])
    else:
        first_epoch = 0
        global_step = 0

    train_iter = iter(train_dataloader)
    train_iter_dynamic = (
        iter(train_dataloader_dynamic)
        if (config.dynamic_training.enabled and train_dataloader_dynamic is not None)
        else None
    )

    history: list[dict[str, float]] = []
    last_saved_ckpt: Optional[str] = None

    def _run_eval_and_track_best(cur_step: int, cur_epoch: int) -> None:
        nonlocal best_eval_reward
        eval_res = evaluate(
            pipeline,
            test_dataloader,
            text_encoders,
            tokenizers,
            config,
            accelerator,
            cur_step,
            eval_reward_fn,
            executor,
            autocast,
            ema,
            transformer_trainable_parameters,
            prompt_cache=prompt_cache,
        )
        if eval_res and REWARD_TOTAL_KEY in eval_res:
            vals = eval_res[REWARD_TOTAL_KEY]
            valid = vals[vals != -10]
            if len(valid) > 0:
                score = float(np.mean(valid))
                if score > best_eval_reward:
                    best_eval_reward = score
                    summary = {
                        "step": int(cur_step),
                        "epoch": int(cur_epoch),
                        "best_eval_reward_total": score,
                        **{
                            f"eval_{k}": float(np.mean(v[v != -10]))
                            for k, v in eval_res.items()
                            if np.any(v != -10)
                        },
                    }
                    export_lora_bundle(
                        os.path.join(config.save_dir, "best_lora"),
                        transformer,
                        accelerator,
                        ema,
                        transformer_trainable_parameters,
                        config,
                        metrics=summary,
                    )
                    if accelerator.is_main_process:
                        print(
                            f"[step={cur_step}] New best eval_reward_total={score:.6f} -> saved best_lora/",
                            flush=True,
                        )

    try:
        if getattr(config, "eval_at_start", False) and first_epoch == 0 and global_step == 0:
            _run_eval_and_track_best(global_step, 0)

        for epoch in range(first_epoch, config.num_epochs):
            # Periodic evaluation and checkpointing at epoch boundary
            if epoch > 0 and config.eval_freq > 0 and epoch % config.eval_freq == 0:
                _run_eval_and_track_best(global_step, epoch)
            if epoch > 0 and config.save_freq > 0 and epoch % config.save_freq == 0:
                last_saved_ckpt = save_ckpt(
                    config.save_dir,
                    transformer,
                    optimizer,
                    global_step,
                    epoch - 1,
                    accelerator,
                    ema,
                    transformer_trainable_parameters,
                    config,
                    best_eval_reward=best_eval_reward,
                )

            #################### SAMPLING ####################
            pipeline.transformer.eval()
            active_sde_indices = _select_sde_window(config, epoch, model_family)
            if active_sde_indices is not None and accelerator.is_main_process:
                print(
                    f"[epoch={epoch}] MixGRPO active SDE window: {active_sde_indices} / {config.sample.num_steps}",
                    flush=True,
                )
            samples = []
            last_rollout_videos = None
            last_rollout_prompts = None

            for i in tqdm(
                range(config.sample.num_batches_per_epoch),
                desc=f"Epoch {epoch}: sampling",
                disable=not accelerator.is_local_main_process,
                position=0,
            ):
                if config.dynamic_training.enabled and train_iter_dynamic is not None:
                    cycle_length = (
                        config.dynamic_training.main_steps + config.dynamic_training.dynamic_steps
                    )
                    step_in_cycle = global_step % max(cycle_length, 1)
                    use_dynamic = step_in_cycle >= config.dynamic_training.main_steps
                    current_sampler = train_sampler_dynamic if use_dynamic else train_sampler_main
                    current_iter = train_iter_dynamic if use_dynamic else train_iter
                    current_sampler.set_epoch(epoch * config.sample.num_batches_per_epoch + i)
                    prompts, prompt_metadata = next(current_iter)
                else:
                    train_sampler.set_epoch(epoch * config.sample.num_batches_per_epoch + i)
                    prompts, prompt_metadata = next(train_iter)

                prompt_embeds = compute_text_embeddings(
                    prompts,
                    text_encoders,
                    tokenizers,
                    max_sequence_length=get_text_max_length(config),
                    device=accelerator.device,
                    model_family=model_family,
                    prompt_cache=prompt_cache,
                    offload=offload_te,
                )
                prompt_ids = tokenizers[0](
                    prompts,
                    padding="max_length",
                    max_length=get_text_max_length(config),
                    truncation=True,
                    return_tensors="pt",
                ).input_ids.to(accelerator.device)
                batch_neg_embeds = (
                    sample_neg_prompt_embeds[: len(prompts)]
                    if len(prompts) <= len(sample_neg_prompt_embeds)
                    else neg_prompt_embed.repeat(len(prompts), 1, 1)
                )

                for j in tqdm(
                    range(config.sample.sample_time_per_prompt),
                    desc=f"Epoch {epoch}: rollout",
                    disable=not accelerator.is_local_main_process,
                    position=1,
                    leave=False,
                ):
                    train_prompts = (
                        remove_camera_keywords_from_prompts(prompts)
                        if getattr(config.sample, "remove_camera_keywords", False)
                        else prompts
                    )
                    force_camera_movement = getattr(config.sample, "force_camera_movement", None) or None
                    frames_per_trajectory = int(config.frames)
                    camera_trajectories, detected_movements_batch, _, _ = (
                        get_camera_trajectories_for_batch(
                            train_prompts,
                            batch_size=len(prompts),
                            frames_per_trajectory=frames_per_trajectory,
                            force_camera_movement=force_camera_movement,
                        )
                    )
                    step_metadata = add_camera_trajectory_metadata(prompt_metadata, camera_trajectories)

                    save_noise_vis = (
                        getattr(config.sample, "save_noise_vis", False) and accelerator.is_main_process
                    )
                    noise_vis_base = (
                        os.path.join(
                            config.save_dir, "noise_vis", f"epoch_{epoch}", f"batch_{i}", f"iter_{j}"
                        )
                        if save_noise_vis
                        else None
                    )

                    latents, latent_callback = prepare_rollout_latents_and_callback(
                        pipeline=pipeline,
                        prompt=train_prompts,
                        batch_size=prompt_embeds.shape[0],
                        num_channels_latents=pipeline.transformer.config.in_channels,
                        height=config.height,
                        width=config.width,
                        num_frames=config.frames,
                        dtype=inference_dtype,
                        device=accelerator.device,
                        vae_scale_factor_temporal=pipeline.vae_scale_factor_temporal,
                        frames_per_trajectory=frames_per_trajectory,
                        force_camera_movement=force_camera_movement,
                        noise_wrap_compute_dtype=getattr(
                            config.sample, "noise_wrap_compute_dtype", "fp32"
                        ),
                        noise_downtemp_interp=getattr(config.sample, "noise_downtemp_interp", "nearest"),
                        noise_downspatial_mode=getattr(
                            config.sample, "noise_downspatial_mode", "resize_noise"
                        ),
                        noise_degradation=getattr(config.sample, "noise_degradation", 0.35),
                        noise_wrap_flow_scale=getattr(config.sample, "noise_wrap_flow_scale", 16),
                        wrap_strength=getattr(config.sample, "wrap_strength", None),
                        wrap_injection_mode=getattr(
                            config.sample, "wrap_injection_mode", "stepwise_delta"
                        ),
                        delta_lowpass_kernel=getattr(config.sample, "delta_lowpass_kernel", 9),
                        stepwise_guidance_steps=getattr(config.sample, "stepwise_guidance_steps", 8),
                        camera_trajectories=camera_trajectories,
                        detected_movements_batch=detected_movements_batch,
                        debug_precompress_vis_dir=(
                            os.path.join(noise_vis_base, "precompress") if noise_vis_base else None
                        ),
                    )

                    with autocast():
                        with torch.no_grad():
                            videos, latents_seq, log_probs_seq, kls_seq = rollout_with_logprob(
                                pipeline,
                                prompt_embeds=prompt_embeds,
                                negative_prompt_embeds=batch_neg_embeds,
                                latents=latents,
                                latent_callback=latent_callback,
                                config=config,
                                num_inference_steps=config.sample.num_steps,
                                deterministic=False,  # Always enable SDE exploration during RL rollouts
                                sde_step_indices=active_sde_indices,
                                save_noise_vis=save_noise_vis,
                                noise_vis_base=noise_vis_base,
                            )

                    last_rollout_videos = videos
                    last_rollout_prompts = list(prompts)

                    save_root = os.path.join(
                        config.save_dir, "rl_videos", f"epoch_{epoch}", f"batch_{i}", f"iter_{j}"
                    )
                    if accelerator.is_main_process and getattr(config.sample, "save_rl_videos", True):
                        try:
                            os.makedirs(save_root, exist_ok=True)
                            with tempfile.TemporaryDirectory() as tmp_vid_dir:
                                for b in range(videos.shape[0]):
                                    vid_np = videos[b].float().cpu().numpy().transpose(0, 2, 3, 1)
                                    frames = [(np.clip(f, 0.0, 1.0) * 255).astype(np.uint8) for f in vid_np]
                                    local_mp4 = os.path.join(tmp_vid_dir, f"vid_{b}.mp4")
                                    imageio.mimsave(
                                        local_mp4,
                                        frames,
                                        fps=8,
                                        codec="libx264",
                                        format="FFMPEG",
                                    )
                                    dst_mp4 = os.path.join(save_root, f"vid_{b}.mp4")
                                    if os.path.exists(dst_mp4):
                                        os.remove(dst_mp4)
                                    shutil.copyfile(local_mp4, dst_mp4)
                            with open(os.path.join(save_root, "prompts.json"), "w", encoding="utf-8") as f:
                                json.dump(list(prompts), f, ensure_ascii=False, indent=2)
                        except Exception as exc:
                            logger.warning(f"Failed to save RL batch videos: {exc}")

                    latents_stacked = torch.stack(latents_seq, dim=1)
                    log_probs_stacked = torch.stack(log_probs_seq, dim=1)
                    kls_stacked = torch.stack(kls_seq, dim=1).detach()
                    timesteps_batch = pipeline.scheduler.timesteps.to(accelerator.device).repeat(
                        len(prompts), 1
                    )
                    if active_sde_indices is not None:
                        sde_idx_tensor = torch.as_tensor(
                            active_sde_indices, device=accelerator.device, dtype=torch.long
                        )
                        sample_timesteps = timesteps_batch[:, sde_idx_tensor]
                        sample_latents = latents_stacked[:, sde_idx_tensor]
                        sample_next_latents = latents_stacked[:, sde_idx_tensor + 1]
                        sample_log_probs = log_probs_stacked[:, sde_idx_tensor]
                        sample_kl = kls_stacked[:, sde_idx_tensor]
                    else:
                        sample_timesteps = timesteps_batch
                        sample_latents = latents_stacked[:, :-1]
                        sample_next_latents = latents_stacked[:, 1:]
                        sample_log_probs = log_probs_stacked
                        sample_kl = kls_stacked

                    reward_future = executor.submit(
                        reward_fn, videos, prompts, step_metadata, only_strict=True
                    )
                    time.sleep(0)

                    samples.append(
                        {
                            "prompt_ids": prompt_ids,
                            "prompt_embeds": prompt_embeds,
                            "negative_prompt_embeds": batch_neg_embeds,
                            "timesteps": sample_timesteps,
                            "latents": sample_latents,
                            "next_latents": sample_next_latents,
                            "log_probs": sample_log_probs,
                            "kl": sample_kl,
                            "rewards": reward_future,
                            "save_root": save_root,
                            "prompts": list(prompts),
                        }
                    )

            # Collect asynchronous reward futures
            trajectory_log_entries = []
            for sample in tqdm(
                samples,
                desc="Waiting for rewards",
                disable=not accelerator.is_local_main_process,
                position=0,
            ):
                rewards_dict, reward_metadata = sample["rewards"].result()
                sample["rewards"] = {
                    key: torch.as_tensor(val, device=accelerator.device, dtype=torch.float32)
                    for key, val in rewards_dict.items()
                }
                if accelerator.is_main_process and getattr(config.sample, "save_rl_videos", True):
                    try:
                        os.makedirs(sample["save_root"], exist_ok=True)
                        copied_paths = []
                        if isinstance(reward_metadata, dict):
                            for idx, src_path in enumerate(
                                reward_metadata.get(TRAJECTORY_COMPARISON_PATHS_KEY, [])
                            ):
                                if not src_path or not os.path.exists(src_path):
                                    copied_paths.append("")
                                    continue
                                dst_path = os.path.join(sample["save_root"], f"trajectory_{idx}.png")
                                shutil.copy2(src_path, dst_path)
                                copied_paths.append(dst_path)

                        per_video = []
                        bsz = len(sample["rewards"][next(iter(sample["rewards"]))])
                        for b in range(bsz):
                            entry = {
                                "prompt": sample["prompts"][b] if b < len(sample["prompts"]) else "",
                                "rewards": {
                                    k: float(sample["rewards"][k][b].item()) for k in sample["rewards"]
                                },
                            }
                            if b < len(copied_paths) and copied_paths[b]:
                                entry["trajectory_comparison_path"] = copied_paths[b]
                                trajectory_log_entries.append(
                                    {
                                        "path": copied_paths[b],
                                        "prompt": entry["prompt"],
                                        "reward": entry["rewards"].get(REWARD_TOTAL_KEY),
                                    }
                                )
                            per_video.append(entry)
                        with open(
                            os.path.join(sample["save_root"], "rewards.json"), "w", encoding="utf-8"
                        ) as handle:
                            json.dump(per_video, handle, ensure_ascii=False, indent=2)
                    except Exception as exc:
                        logger.warning(f"Failed to save rewards.json: {exc}")

                sample.pop("save_root", None)
                sample.pop("prompts", None)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

            # Collate across rollout batches
            collated: dict[str, Any] = {}
            for key in samples[0].keys():
                if isinstance(samples[0][key], dict):
                    sub_keys = set(samples[0][key].keys())
                    for s in samples[1:]:
                        sub_keys &= set(s[key].keys())
                    collated[key] = {
                        sub_key: torch.cat([s[key][sub_key] for s in samples], dim=0)
                        for sub_key in sorted(sub_keys)
                    }
                else:
                    collated[key] = torch.cat([s[key] for s in samples], dim=0)
            samples = collated

            if accelerator.is_main_process and _wandb_enabled(config, accelerator) and last_rollout_videos is not None:
                last_rewards_slice = (
                    samples["rewards"][REWARD_TOTAL_KEY][-len(last_rollout_videos) :].cpu().tolist()
                )
                with tempfile.TemporaryDirectory() as tmpdir:
                    num_vis = min(15, len(last_rollout_videos))
                    chosen = random.sample(range(len(last_rollout_videos)), num_vis)
                    for out_idx, src_idx in enumerate(chosen):
                        vid_np = last_rollout_videos[src_idx].float().cpu().numpy().transpose(0, 2, 3, 1)
                        frames = [(np.clip(f, 0.0, 1.0) * 255).astype(np.uint8) for f in vid_np]
                        imageio.mimsave(
                            os.path.join(tmpdir, f"{out_idx}.mp4"),
                            frames,
                            fps=8,
                            codec="libx264",
                            format="FFMPEG",
                        )
                    train_payload: dict[str, Any] = {
                        "video": [
                            wandb.Video(
                                os.path.join(tmpdir, f"{out_idx}.mp4"),
                                caption=f"{last_rollout_prompts[src_idx]:.100} | total: {last_rewards_slice[src_idx]:.2f}",
                                format="mp4",
                                fps=8,
                            )
                            for out_idx, src_idx in enumerate(chosen)
                        ]
                    }
                    if trajectory_log_entries:
                        train_payload["trajectory"] = [
                            wandb.Image(
                                item["path"],
                                caption=(
                                    f"{item['prompt']:.200} | total: {item['reward']:.2f}"
                                    if item.get("reward") is not None
                                    else item["prompt"][:200]
                                ),
                            )
                            for item in trajectory_log_entries[: min(8, len(trajectory_log_entries))]
                        ]
                    _safe_log(accelerator, train_payload, step=global_step)

            samples["rewards"][RAW_REWARD_TOTAL_KEY] = samples["rewards"][REWARD_TOTAL_KEY]
            samples["rewards"][REWARD_TOTAL_KEY] = (
                samples["rewards"][REWARD_TOTAL_KEY].unsqueeze(-1)
                - float(getattr(config.sample, "kl_reward", 0.0)) * samples["kl"]
            )

            gathered_rewards = {
                key: accelerator.gather(val).cpu().numpy() for key, val in samples["rewards"].items()
            }
            _safe_log(
                accelerator,
                {
                    "epoch": epoch,
                    **{
                        f"reward_{key}": float(val.mean())
                        for key, val in gathered_rewards.items()
                        if "_strict_accuracy" not in key and "_accuracy" not in key
                    },
                    "kl": float(samples["kl"].mean().item()),
                    "kl_abs": float(samples["kl"].abs().mean().item()),
                },
                step=global_step,
                save_dir=config.save_dir,
            )

            if config.per_prompt_stat_tracking and stat_tracker is not None:
                gathered_prompt_ids = accelerator.gather(samples["prompt_ids"]).cpu().numpy()
                gathered_prompts = pipeline.tokenizer.batch_decode(
                    gathered_prompt_ids, skip_special_tokens=True
                )
                # Reduce along timestep dim for per-prompt stats when kl_reward == 0,
                # or normalize per timestep when kl_reward != 0.
                reward_matrix = gathered_rewards[REWARD_TOTAL_KEY]
                if reward_matrix.ndim == 2:
                    adv_cols = []
                    for t_idx in range(reward_matrix.shape[1]):
                        stat_tracker.clear()
                        adv_cols.append(stat_tracker.update(gathered_prompts, reward_matrix[:, t_idx]))
                    advantages_np = np.stack(adv_cols, axis=1)
                    stat_tracker.clear()
                    stat_tracker.update(gathered_prompts, gathered_rewards[RAW_REWARD_TOTAL_KEY])
                else:
                    advantages_np = stat_tracker.update(gathered_prompts, reward_matrix)[:, None]

                group_size, trained_prompt_num = stat_tracker.get_stats()
                zero_std_ratio = calculate_zero_std_ratio(gathered_prompts, gathered_rewards)
                _safe_log(
                    accelerator,
                    {
                        "group_size": group_size,
                        "trained_prompt_num": trained_prompt_num,
                        "zero_std_ratio": zero_std_ratio,
                    },
                    step=global_step,
                    save_dir=config.save_dir,
                )
                stat_tracker.clear()
            else:
                reward_matrix = gathered_rewards[REWARD_TOTAL_KEY]
                advantages_np = (reward_matrix - reward_matrix.mean()) / (reward_matrix.std() + 1e-4)

            advantages_tensor = torch.as_tensor(advantages_np, dtype=torch.float32)
            samples["advantages"] = (
                advantages_tensor.reshape(accelerator.num_processes, -1, advantages_tensor.shape[-1])[
                    accelerator.process_index
                ]
                .to(accelerator.device)
            )
            del samples["rewards"]
            del samples["prompt_ids"]

            total_batch_size, num_timesteps = samples["timesteps"].shape
            expected_steps = (
                len(active_sde_indices) if active_sde_indices is not None else int(config.sample.num_steps)
            )
            assert num_timesteps == expected_steps, f"{num_timesteps} != {expected_steps}"

            #################### TRAINING ####################
            for inner_epoch in range(config.train.num_inner_epochs):
                # Shuffle batch order and sample random timestep permutations per sample
                batch_perm = torch.randperm(total_batch_size, device=accelerator.device)
                epoch_samples = {k: v[batch_perm] for k, v in samples.items()}

                time_perms = torch.stack(
                    [
                        torch.randperm(num_timesteps, device=accelerator.device)
                        for _ in range(total_batch_size)
                    ]
                )
                row_idx = torch.arange(total_batch_size, device=accelerator.device)[:, None]
                for key in ("timesteps", "latents", "next_latents", "log_probs", "advantages"):
                    epoch_samples[key] = epoch_samples[key][row_idx, time_perms]

                micro_batch = max(1, min(int(config.train.batch_size), total_batch_size))
                samples_batched = [
                    {k: v[start : start + micro_batch] for k, v in epoch_samples.items()}
                    for start in range(0, total_batch_size, micro_batch)
                ]

                transformer.train()
                info: dict[str, list[torch.Tensor]] = defaultdict(list)

                for sample in tqdm(
                    samples_batched,
                    desc=f"Epoch {epoch}.{inner_epoch}: training",
                    position=0,
                    disable=not accelerator.is_local_main_process,
                ):
                    embeds = sample["prompt_embeds"]
                    negative_embeds = (
                        neg_prompt_embed.repeat(len(embeds), 1, 1) if config.train.cfg else None
                    )

                    for j in tqdm(
                        train_timesteps,
                        desc="Timestep",
                        position=1,
                        leave=False,
                        disable=not accelerator.is_local_main_process,
                    ):
                        with accelerator.accumulate(transformer):
                            with autocast():
                                _, log_prob, prev_sample_mean, std_dev_t, dt = compute_log_prob(
                                    transformer, pipeline, sample, j, embeds, negative_embeds, config
                                )
                                if config.train.beta > 0:
                                    with torch.no_grad():
                                        with _disable_adapter_ctx(transformer, accelerator):
                                            _, _, prev_sample_mean_ref, _, dt_ref = compute_log_prob(
                                                transformer,
                                                pipeline,
                                                sample,
                                                j,
                                                embeds,
                                                negative_embeds,
                                                config,
                                            )

                            advantages = torch.clamp(
                                sample["advantages"][:, j],
                                -float(config.train.adv_clip_max),
                                float(config.train.adv_clip_max),
                            )
                            ratio = torch.exp(log_prob - sample["log_probs"][:, j])
                            unclipped_loss = -advantages * ratio
                            clipped_loss = -advantages * torch.clamp(
                                ratio,
                                1.0 - float(config.train.clip_range),
                                1.0 + float(config.train.clip_range),
                            )
                            policy_loss = torch.mean(torch.maximum(unclipped_loss, clipped_loss))

                            if config.train.beta > 0:
                                kl_loss = compute_kl_loss(
                                    prev_sample_mean,
                                    prev_sample_mean_ref,
                                    std_dev_t,
                                    dt_ref,
                                    model_family,
                                )
                                loss = policy_loss + float(config.train.beta) * kl_loss
                            else:
                                kl_loss = torch.zeros((), device=policy_loss.device)
                                loss = policy_loss

                            info["approx_kl"].append(
                                0.5 * torch.mean((log_prob - sample["log_probs"][:, j]) ** 2).detach()
                            )
                            info["clipfrac"].append(
                                torch.mean((torch.abs(ratio - 1.0) > config.train.clip_range).float()).detach()
                            )
                            info["policy_loss"].append(policy_loss.detach())
                            if config.train.beta > 0:
                                info["kl_loss"].append(kl_loss.detach())
                            info["loss"].append(loss.detach())

                            accelerator.backward(loss)
                            if accelerator.sync_gradients:
                                accelerator.clip_grad_norm_(
                                    transformer_trainable_parameters, config.train.max_grad_norm
                                )
                            optimizer.step()
                            optimizer.zero_grad()

                        if accelerator.sync_gradients:
                            reduced_info = {
                                k: float(accelerator.reduce(torch.mean(torch.stack(v)), reduction="mean").item())
                                for k, v in info.items()
                            }
                            reduced_info.update({"epoch": epoch, "inner_epoch": inner_epoch})
                            _safe_log(accelerator, reduced_info, step=global_step, save_dir=config.save_dir)
                            history.append(reduced_info)
                            if config.train.ema and ema is not None:
                                ema.step(transformer_trainable_parameters, global_step)
                            global_step += 1
                            info = defaultdict(list)

        if config.eval_freq > 0 and global_step > 0:
            _run_eval_and_track_best(global_step, config.num_epochs)

        if config.save_freq > 0 and global_step > 0:
            last_saved_ckpt = save_ckpt(
                config.save_dir,
                transformer,
                optimizer,
                global_step,
                max(first_epoch, config.num_epochs - 1),
                accelerator,
                ema,
                transformer_trainable_parameters,
                config,
                best_eval_reward=best_eval_reward,
            )
            export_lora_bundle(
                os.path.join(config.save_dir, "final_lora"),
                transformer,
                accelerator,
                ema,
                transformer_trainable_parameters,
                config,
                metrics={"global_step": int(global_step), "best_eval_reward_total": best_eval_reward},
            )
    finally:
        executor.shutdown(wait=True)
        accelerator.wait_for_everyone()
        if use_wandb:
            accelerator.end_training()
        if (
            pipeline is None
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
        ):
            torch.distributed.destroy_process_group()

    return {
        "global_step": global_step,
        "history": history,
        "last_checkpoint": last_saved_ckpt,
    }


def main(_):
    run_training(FLAGS.config)


if __name__ == "__main__":
    app.run(main)
