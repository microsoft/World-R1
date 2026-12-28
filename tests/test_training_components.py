"""Unit tests for refactored World-R1 training components, config, Qwen3-VL 5.x compat, and rewards."""

import importlib.util
import os
import types
import unittest

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from flow_grpo.diffusers_patch.camera_trajectory_utils import remove_camera_keywords_from_prompts
from flow_grpo.diffusers_patch.wan_prompt_embedding import encode_prompt
from flow_grpo.ema import EMAModuleWrapper
from flow_grpo.rewards import REWARD_3D, REWARD_GENERAL, REWARD_TOTAL, _decode_pickle_response, multi_score
from flow_grpo.stat_tracking import PerPromptStatTracker
from reward_server.reward_3d import LocalQwenVLScorer
from scripts.train_world_r1 import DistributedKRepeatSampler


class TrainingComponentsTest(unittest.TestCase):
    def test_config_loads_without_imp_module(self):
        cfg_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "config", "world_r1.py"))
        spec = importlib.util.spec_from_file_location("world_r1_cfg_test", cfg_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name in (
            "world_r1_small",
            "world_r1_large",
            "world_r1_cogvideox_5b",
            "world_r1_debug",
            "world_r1_fast_8gpu",
        ):
            cfg = module.get_config(name)
            self.assertGreater(cfg.train.gradient_accumulation_steps, 0)
            self.assertEqual(cfg.dynamic_training.skip_3d_rewards, ["reward_3d"])

    def test_ema_cpu_clone_no_aliasing_and_generator_safe(self):
        layer = nn.Linear(4, 4)
        orig_weight = layer.weight.detach().clone()
        ema = EMAModuleWrapper(layer.parameters(), decay=0.5, update_step_interval=1, device=torch.device("cpu"))

        with torch.no_grad():
            layer.weight.add_(5.0)
        modified_weight = layer.weight.detach().clone()
        ema.step(layer.parameters(), optimization_step=0)

        # Passing a generator directly must work and NOT alias CPU temp storage!
        ema.copy_ema_to((p for p in layer.parameters()), store_temp=True)
        self.assertFalse(torch.allclose(layer.weight, modified_weight))
        self.assertFalse(torch.allclose(layer.weight, orig_weight))

        # Restoring temp must recover exact pre-EMA weights (not overwritten by EMA!)
        ema.copy_temp_to(layer.parameters())
        torch.testing.assert_close(layer.weight, modified_weight)

        # State dict round-trip
        sd = ema.state_dict()
        ema2 = EMAModuleWrapper(layer.parameters(), decay=0.9, update_step_interval=4)
        ema2.load_state_dict(sd)
        self.assertEqual(ema2.decay, 0.5)
        self.assertEqual(ema2.update_step_interval, 1)
        for p1, p2 in zip(ema.ema_parameters, ema2.ema_parameters):
            torch.testing.assert_close(p1, p2)

    def test_stat_tracker_repeated_updates_and_size_one_dpo(self):
        tracker = PerPromptStatTracker(global_std=False)
        adv1 = tracker.update(["p1", "p1", "p2"], [1.0, 3.0, 2.0], type="grpo")
        # Calling update() again without clear() previously crashed because stats became ndarray
        adv2 = tracker.update(["p1", "p2"], [2.0, 4.0], type="grpo")
        self.assertEqual(adv1.shape, (3,))
        self.assertEqual(adv2.shape, (2,))
        self.assertEqual(tracker.history_prompts, {"p1", "p2"})

        # Size-1 DPO group must not raise IndexError
        dpo_adv = tracker.update(["only_one"], [1.5], type="dpo")
        np.testing.assert_array_equal(dpo_adv, np.array([0.0]))

        # Size-2 identical rewards DPO
        dpo_tie = tracker.update(["tie", "tie"], [1.0, 1.0], type="dpo")
        np.testing.assert_array_equal(dpo_tie, np.array([-1.0, 1.0]))

    def test_distributed_k_repeat_sampler_epoch_zero_and_single_gpu(self):
        dataset = list(range(20))
        # Multi-GPU case: 4 ranks * batch_size 1 = 4, k = 2 -> exact 2 repeats per step from epoch 0!
        samplers = [
            DistributedKRepeatSampler(dataset, batch_size=1, k=2, num_replicas=4, rank=r, seed=7)
            for r in range(4)
        ]
        iters = [iter(s) for s in samplers]
        for step in range(3):
            step_indices = []
            for s, it in zip(samplers, iters):
                s.set_epoch(step)
                step_indices.extend(next(it))
            counts = {idx: step_indices.count(idx) for idx in set(step_indices)}
            self.assertEqual(len(step_indices), 4)
            self.assertTrue(all(c == 2 for c in counts.values()), f"Bad counts at step {step}: {counts}")

        # Single-GPU case: 1 rank * batch_size 1, k = 2 -> exact 2 repeats across every 2 steps!
        single = DistributedKRepeatSampler(dataset, batch_size=1, k=2, num_replicas=1, rank=0, seed=7)
        it = iter(single)
        pair = []
        for step in range(2):
            single.set_epoch(step)
            pair.extend(next(it))
        self.assertEqual(len(pair), 2)
        self.assertEqual(pair[0], pair[1])

    def test_wan_prompt_embedding_respects_device_and_dtype(self):
        class _DummyTok:
            def __call__(self, prompts, **kwargs):
                bsz = len(prompts)
                seq = kwargs["max_length"]
                return types.SimpleNamespace(
                    input_ids=torch.ones((bsz, seq), dtype=torch.long),
                    attention_mask=torch.tensor([[1, 1, 0, 0]] * bsz, dtype=torch.long),
                )

        class _DummyEnc(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(10, 6)

            @property
            def device(self):
                return self.emb.weight.device

            @property
            def dtype(self):
                return self.emb.weight.dtype

            def forward(self, ids, mask):
                return types.SimpleNamespace(last_hidden_state=self.emb(ids))

        enc = _DummyEnc()
        tok = _DummyTok()
        out = encode_prompt(enc, tok, "hello", max_sequence_length=4, dtype=torch.float64)
        self.assertEqual(out.shape, (1, 4, 6))
        self.assertEqual(out.dtype, torch.float64)
        # Padded tail positions (2, 3) should be zeroed
        torch.testing.assert_close(out[:, 2:], torch.zeros(1, 2, 6, dtype=torch.float64))

        with self.assertRaises(ValueError):
            encode_prompt(enc, tok, None)

    def test_remove_camera_keywords_cleans_stray_punctuation(self):
        prompt = "Camera push in, then pan left. A red fox walks through snow."
        cleaned = remove_camera_keywords_from_prompts(prompt)
        self.assertEqual(cleaned, "A red fox walks through snow.")

    def test_qwen_vl_scorer_forwards_mm_token_type_ids_and_dynamic_digits(self):
        captured = {}
        generate_called = {"count": 0}
        # Deliberately map digits '0'..'9' to token IDs 30..39 (NOT hardcoded 15..24!)
        digit_offset = 30

        class _FakeTokenizer:
            def encode(self, text, add_special_tokens=False):
                return [digit_offset + int(text)]

        class _FakeProcessor:
            def __init__(self):
                self.tokenizer = _FakeTokenizer()

            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
                return "prompt"

            def __call__(self, text, images=None, videos=None, padding=True, return_tensors="pt"):
                return {
                    "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
                    "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
                    "pixel_values": torch.randn(1, 3, 8, 8),
                    "mm_token_type_ids": torch.tensor([[0, 1, 0]], dtype=torch.long),
                }

            def batch_decode(self, ids, **kwargs):
                return ["9"]

        class _FakeQwenModel(nn.Module):
            def forward(self, **kwargs):
                captured.update(kwargs)
                if "mm_token_type_ids" not in kwargs:
                    raise ValueError("Transformers 5.x requires mm_token_type_ids")
                logits = torch.full((1, 3, 50), -10.0)
                logits[0, 2, digit_offset + 9] = 10.0  # Strongly predict digit '9'
                return types.SimpleNamespace(logits=logits)

            def generate(self, **kwargs):
                generate_called["count"] += 1
                return torch.tensor([[1, 2, 3, digit_offset + 9]])

        scorer = LocalQwenVLScorer(
            device=torch.device("cpu"),
            dtype=torch.float32,
            model=_FakeQwenModel(),
            processor=_FakeProcessor(),
            vision_processor=lambda msgs: ([Image.new("RGB", (8, 8))], None),
            debug_generate=False,
        )
        scores = scorer(["Camera orbit left"], [torch.zeros(1, 3, 8, 8)])
        self.assertIn("mm_token_type_ids", captured)
        self.assertEqual(generate_called["count"], 0)
        self.assertAlmostEqual(scores[0], 1.0, places=3)

    def test_multi_score_per_item_dynamic_masking_and_http_error_handling(self):
        seen_3d_prompts = []

        def fake_3d(images, prompts, metadata):
            seen_3d_prompts.extend(prompts)
            return [2.0] * len(prompts), {"score_reconstruction": [0.8] * len(prompts)}

        def fake_general(images, prompts, metadata):
            return [0.5] * len(prompts), {}

        fn = multi_score(
            device=torch.device("cpu"),
            score_dict={REWARD_3D: 1.0, REWARD_GENERAL: 1.0},
            skip_3d_rewards=[REWARD_3D],
            reward_fns_override={REWARD_3D: fake_3d, REWARD_GENERAL: fake_general},
        )
        images = torch.zeros(3, 2, 3, 8, 8)
        prompts = ["static_a", "dynamic_b", "static_c"]
        metadata = [{"is_dynamic": False}, {"is_dynamic": True}, {"is_dynamic": False}]

        results, _ = fn(images, prompts, metadata)
        # Only static items were sent to reward_3d; dynamic item was zero-filled, NOT dropping static items!
        self.assertEqual(seen_3d_prompts, ["static_a", "static_c"])
        self.assertEqual(results[REWARD_3D], [2.0, 0.0, 2.0])
        self.assertEqual(results[REWARD_GENERAL], [0.5, 0.5, 0.5])
        self.assertEqual(results[REWARD_TOTAL], [2.5, 0.5, 2.5])

        # HTTP 500 surfaces readable error instead of opaque UnpicklingError
        fake_resp = types.SimpleNamespace(ok=False, status_code=500, url="http://127.0.0.1:8089", content=b"Traceback: boom")
        with self.assertRaisesRegex(RuntimeError, "HTTP 500.*Traceback: boom"):
            _decode_pickle_response(fake_resp, "reward_3d")


if __name__ == "__main__":
    unittest.main()
