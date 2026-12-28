"""Unit tests verifying Flow-GRPO SDE/DDIM log-prob math, KL reduction, and rollout/train parity."""

import contextlib
import types
import unittest

import torch
import torch.nn as nn
from diffusers import CogVideoXDDIMScheduler, FlowMatchEulerDiscreteScheduler

from flow_grpo.diffusers_patch.camera_trajectory_utils import build_stepwise_delta_callback
from flow_grpo.diffusers_patch.cogvideox_pipeline_with_logprob import ddim_step_with_logprob
from flow_grpo.diffusers_patch.wan_pipeline_with_logprob import (
    WanPipelineOutput,
    sde_step_with_logprob,
    wan_pipeline_with_logprob,
)
from scripts.train_world_r1 import compute_kl_loss, compute_log_prob


class _TinyWanTransformer(nn.Module):
    def __init__(self, channels: int = 4, hidden: int = 8):
        super().__init__()
        self.config = types.SimpleNamespace(in_channels=channels)
        self.base_proj = nn.Linear(channels, channels)
        self.adapter_proj = nn.Linear(channels, channels)
        nn.init.normal_(self.adapter_proj.weight, std=0.2)
        self._adapter_enabled = True

    @property
    def dtype(self):
        return self.base_proj.weight.dtype

    @contextlib.contextmanager
    def disable_adapter(self):
        prev = self._adapter_enabled
        self._adapter_enabled = False
        try:
            yield
        finally:
            self._adapter_enabled = prev

    def forward(self, hidden_states, timestep, encoder_hidden_states, attention_kwargs=None, return_dict=False):
        # hidden_states: [B, C, T, H, W]
        x = hidden_states.permute(0, 2, 3, 4, 1)
        out = self.base_proj(x)
        if self._adapter_enabled:
            out = out + self.adapter_proj(x)
        cond_bias = encoder_hidden_states.mean(dim=(1, 2)).view(-1, 1, 1, 1, 1) * 0.05
        t_bias = (timestep.float() / 1000.0).view(-1, 1, 1, 1, 1) * 0.1
        out = (out + cond_bias + t_bias).permute(0, 4, 1, 2, 3).contiguous()
        return (out,)


class _DummyWanPipeline:
    def __init__(self, channels: int = 4):
        self.transformer = _TinyWanTransformer(channels=channels)
        self.scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000)
        self.vae_scale_factor_temporal = 4
        self.config = types.SimpleNamespace(boundary_ratio=None, expand_timesteps=False)
        self._execution_device = torch.device("cpu")
        self._guidance_scale = 5.0

    @property
    def do_classifier_free_guidance(self):
        return self._guidance_scale > 1.0

    def check_inputs(self, *args, **kwargs):
        return None

    def encode_prompt(
        self,
        prompt=None,
        negative_prompt=None,
        do_classifier_free_guidance=True,
        num_videos_per_prompt=1,
        prompt_embeds=None,
        negative_prompt_embeds=None,
        max_sequence_length=32,
        device=None,
    ):
        return prompt_embeds, negative_prompt_embeds

    def progress_bar(self, total=None):
        class _DummyBar:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def update(self, n=1):
                pass

        return _DummyBar()

    def maybe_free_model_hooks(self):
        pass


class FlowGRPOMathTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)

    def test_sde_step_stochasticity_and_determinism(self):
        sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000)
        sched.set_timesteps(6)
        sample = torch.randn(2, 4, 3, 4, 4)
        model_out = torch.randn_like(sample)
        t_batch = sched.timesteps[1].expand(2)

        g1 = torch.Generator().manual_seed(1)
        g2 = torch.Generator().manual_seed(2)
        next1, lp1, mean1, std1 = sde_step_with_logprob(
            sched, model_out, t_batch, sample, noise_level=0.7, generator=g1, deterministic=False
        )
        next2, lp2, mean2, std2 = sde_step_with_logprob(
            sched, model_out, t_batch, sample, noise_level=0.7, generator=g2, deterministic=False
        )
        # Stochastic exploration produces distinct samples from the same mean
        torch.testing.assert_close(mean1, mean2)
        torch.testing.assert_close(std1, std2)
        self.assertGreater((next1 - next2).abs().mean().item(), 1e-3)
        self.assertTrue(torch.isfinite(lp1).all())

        # Re-evaluating log_prob with prev_sample=next1 matches rollout log_prob exactly
        _, lp1_recheck, _, _ = sde_step_with_logprob(
            sched, model_out, t_batch, sample, noise_level=0.7, prev_sample=next1, deterministic=False
        )
        torch.testing.assert_close(lp1_recheck, lp1, atol=1e-6, rtol=1e-6)

        # Deterministic ODE mode is noise-free and matches Euler update
        det1, _, det_mean, det_std = sde_step_with_logprob(
            sched, model_out, t_batch, sample, noise_level=0.7, deterministic=True
        )
        torch.testing.assert_close(det1, det_mean)
        self.assertEqual(det_std.abs().max().item(), 0.0)

    def test_wan_rollout_and_compute_log_prob_exact_parity(self):
        pipe = _DummyWanPipeline(channels=4)
        batch_size = 2
        prompt_embeds = torch.randn(batch_size, 8, 16)
        neg_embeds = torch.randn(batch_size, 8, 16)
        init_latents = torch.randn(batch_size, 4, 3, 4, 4)
        delta_low = torch.randn_like(init_latents)
        callback = build_stepwise_delta_callback(delta_low, wrap_strength=0.4, guidance_steps=2)

        output, all_latents, all_log_probs, all_kl = wan_pipeline_with_logprob(
            pipe,
            latents=init_latents,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=neg_embeds,
            height=32,
            width=32,
            num_frames=9,
            num_inference_steps=5,
            guidance_scale=5.0,
            output_type="latent",
            return_dict=True,
            noise_level=0.7,
            deterministic=False,
            kl_reward=0.1,
            callback_on_step_end=callback,
            callback_on_step_end_tensor_inputs=["latents"],
        )

        self.assertIsInstance(output, WanPipelineOutput)
        self.assertEqual(len(all_latents), 6)
        self.assertEqual(len(all_log_probs), 5)
        self.assertEqual(len(all_kl), 5)
        # kl_reward > 0 with CFG enabled produces positive finite KL
        kl_tensor = torch.stack(all_kl, dim=1)
        self.assertTrue(torch.isfinite(kl_tensor).all())
        self.assertGreater(kl_tensor.mean().item(), 0.0)

        latents_stacked = torch.stack(all_latents, dim=1)
        sample = {
            "timesteps": pipe.scheduler.timesteps.repeat(batch_size, 1),
            "latents": latents_stacked[:, :-1],
            "next_latents": latents_stacked[:, 1:],
        }
        config = types.SimpleNamespace(
            model_family="wan",
            train=types.SimpleNamespace(cfg=True),
            sample=types.SimpleNamespace(guidance_scale=5.0, noise_level=0.7),
        )

        # Before any gradient step, policy ratio exp(log_prob - old_log_prob) MUST be exactly 1.0!
        for j in range(5):
            _, recomputed_lp, _, _, _ = compute_log_prob(
                pipe.transformer, pipe, sample, j, prompt_embeds, neg_embeds, config
            )
            ratio = torch.exp(recomputed_lp - all_log_probs[j])
            torch.testing.assert_close(ratio, torch.ones_like(ratio), atol=1e-5, rtol=1e-5)

    def test_compute_kl_loss_reduces_all_5d_dimensions(self):
        mean = torch.zeros(2, 4, 3, 4, 5)
        ref = torch.zeros_like(mean)
        ref[..., -1] = 2.0  # Difference ONLY in the last width column (dim=4)
        std_dev_t = torch.ones(2, 1, 1, 1, 1)
        dt_ref = torch.ones(2, 1, 1, 1, 1)

        kl_wan = compute_kl_loss(mean, ref, std_dev_t, dt_ref, model_family="wan")
        self.assertEqual(kl_wan.ndim, 0)
        # 1 out of 5 width columns has diff^2 / 2 = 4 / 2 = 2 -> mean = 0.4
        self.assertAlmostEqual(kl_wan.item(), 0.4, places=5)

        kl_cog = compute_kl_loss(mean, ref, std_dev_t, dt_ref, model_family="cogvideox")
        self.assertEqual(kl_cog.ndim, 0)
        self.assertAlmostEqual(kl_cog.item(), 0.4, places=5)

    def test_cogvideox_ddim_step_log_prob_parity(self):
        sched = CogVideoXDDIMScheduler(num_train_timesteps=1000)
        sched.set_timesteps(10)
        sample = torch.randn(2, 3, 4, 4, 4)
        model_out = torch.randn_like(sample)
        t_batch = sched.timesteps[2].expand(2)

        prev_sample, lp_rollout, _, _ = ddim_step_with_logprob(
            sched, model_out, t_batch, sample, noise_level=0.7, deterministic=False
        )
        _, lp_train, _, _ = ddim_step_with_logprob(
            sched, model_out, t_batch, sample, noise_level=0.7, prev_sample=prev_sample, deterministic=False
        )
        torch.testing.assert_close(lp_train, lp_rollout, atol=1e-6, rtol=1e-6)

        # Passing prev_sample with deterministic=True must NOT overwrite prev_sample
        returned_prev, _, _, _ = ddim_step_with_logprob(
            sched, model_out, t_batch, sample, noise_level=0.7, prev_sample=prev_sample, deterministic=True
        )
        torch.testing.assert_close(returned_prev, prev_sample)


if __name__ == "__main__":
    unittest.main()
