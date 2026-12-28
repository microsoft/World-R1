import unittest
from math import sqrt

import torch
from torch.testing import assert_close

from flow_grpo.diffusers_patch import camera_trajectory_utils as cam


class NoiseWarpTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(0)

    def test_resize_uses_every_pixel_once(self):
        basis = torch.eye(16).reshape(16, 4, 4)
        for size in ((2, 2), (2, 4), (4, 2), (3, 3)):
            resized = cam.resize_noise(basis, size)
            self.assertTrue((resized.count_nonzero(dim=(1, 2)) == 1).all())
            assert_close(resized.square().sum(0), torch.ones(size))

    def test_regaussianize_groups_whole_vectors(self):
        noise = torch.randn(4, 2, 2)
        noise[0] = 0
        noise[:, 1, 1] = noise[:, 1, 0]
        out, counts = cam.regaussianize(noise)
        assert_close(counts, torch.tensor([[[1, 1], [2, 2]]]))
        assert_close(out[:, 0], noise[:, 0])
        assert_close(out[:, 1].sum(1), sqrt(2) * noise[:, 1, 0])

    def test_source_ids_default_to_all_valid(self):
        noise = torch.randn(4, 2, 2)
        noise[:, 0, 1] = noise[:, 0, 0]
        ids = torch.tensor([[0, 0], [1, 2]])
        out, counts = cam.regaussianize(noise, source_ids=ids)
        assert_close(counts, torch.tensor([[[2, 2], [1, 1]]]))
        assert_close(out[:, 0].sum(1), sqrt(2) * noise[:, 0, 0])
        assert_close(out[:, 1], noise[:, 1])

    def test_regaussianize_preserves_dtype(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                noise = torch.randn(4, 2, 2, dtype=dtype)
                out, counts = cam.regaussianize(noise)
                assert_close(out, noise, atol=0, rtol=0)
                self.assertEqual(counts.dtype, torch.long)

    def test_equal_vectors_at_distinct_sources(self):
        noise = torch.randn(4, 2, 6)
        noise[:, :, 1] = noise[:, :, 0]
        state = cam.noise_to_xyωc(noise)
        flow = torch.zeros_like(state[:2])
        for dx in (0, -0.5, 0.5):
            flow[0] = dx
            assert_close(cam.warp_xyωc(state, flow)[3:], noise, rtol=0, atol=0)

    def test_edge_split_only_lasts_one_step(self):
        noise = torch.randn(4, 2, 6)
        state = cam.noise_to_xyωc(noise)
        flow = torch.zeros_like(state[:2])
        flow[0, :, -1] = 1
        for expand_only in (False, True):
            out = cam.warp_xyωc(state, flow, expand_only=expand_only)
            assert_close(out[3:, :, -2:].sum(-1), sqrt(2) * noise[:, :, -2])
            assert_close(out[2, :, -1], out[2, :, -2])
            assert_close(cam.warp_xyωc(out, torch.zeros_like(flow))[3:], out[3:])

    def test_uncovered_pixels_receive_fresh_noise(self):
        noise = torch.randn(4, 2, 6)
        state = cam.noise_to_xyωc(noise)
        flow = torch.zeros_like(state[:2])
        flow[0] = 1
        out = cam.warp_xyωc(state, flow)
        assert_close(out[3:, :, 1:], noise[:, :, :-1])
        assert_close(out[2, :, 0], out[2, :, 1])
        self.assertFalse(torch.equal(out[3:, :, 0], cam.warp_xyωc(state, flow)[3:, :, 0]))

    def test_split_and_merge_count_only_valid_sources(self):
        noise = torch.randn(4, 2, 4)
        noise[:, 0, 1] = 0
        flow = torch.zeros_like(noise[:2])
        flow[0] = torch.tensor([0, -2, 1, 0])
        out = cam.warp_xyωc(cam.noise_to_xyωc(noise), flow)[3:]
        assert_close(out[:, :, 2], noise[:, :, 1])
        # x3 → (y1, y3), y3 = (x2 + 0.5 * sibling) / sqrt(1 + 0.5²)
        sibling = 2 * (sqrt(1.25) * out[:, :, 3] - noise[:, :, 2])
        assert_close(sibling + out[:, :, 1], sqrt(2) * noise[:, :, 3])

    def test_expand_only_keeps_interpolation(self):
        state = cam.noise_to_xyωc(torch.randn(4, 2, 6))
        flow = torch.zeros_like(state[:2])
        flow[0] = 0.25
        for mode in ("nearest", "bilinear", "bicubic"):
            ref = cam.torch_remap_image(state, *-flow, relative=True, interp=mode)
            assert_close(cam.warp_xyωc(state, flow, expand_only=mode), ref)

    def test_flow_scales_once_per_axis(self):
        ones = torch.ones(8, 8)
        for h, w, scale in ((8, 16, 1), (16, 8, 1), (8, 8, 2)):
            warper = cam.NoiseWarper(4, h, w, "cpu", scale_factor=scale)
            before = warper.noise
            after = warper(ones, ones).noise
            dy, dx = h // 8, w // 8
            assert_close(after[:, dy:, dx:], before[:, :-dy, :-dx])

    def test_lowpass_is_independent_per_sample(self):
        base = torch.randn(2, 4, 3, 8, 8)
        wrapped = torch.randn_like(base)
        batch = cam.apply_wrap_strength_to_latents(base, wrapped, 0.4)
        for b, w, result in zip(base.split(1), wrapped.split(1), batch.split(1)):
            assert_close(result, cam.apply_wrap_strength_to_latents(b, w, 0.4))
