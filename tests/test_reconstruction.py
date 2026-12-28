import unittest

import torch

from reward_server.depth_anything_3.model.utils.gs_renderer import _pixel_intrinsics, _render_cameras
from reward_server.reward_3d import _lpips_inputs


class ReconstructionTest(unittest.TestCase):
    def test_original_views_match_the_input_frames(self):
        w2c = torch.eye(4).repeat(1, 81, 1, 1)
        w2c[0, :, 0, 3] = torch.linspace(0, -220, 81)
        K = torch.tensor([[600., 0., 252.], [0., 600., 147.], [0., 0., 1.]]).expand(1, 81, 3, 3)
        poses, normalized = _render_cameras(w2c[..., :3, :], K, (294, 504), "original")
        torch.testing.assert_close(poses, w2c)
        torch.testing.assert_close(_pixel_intrinsics(normalized, (294, 504)), K)
        zoom = torch.diag(torch.tensor([512 / 504, 512 / 294, 1.]))
        torch.testing.assert_close(_pixel_intrinsics(normalized, (512, 512)), zoom @ K)
        preview, _ = _render_cameras(w2c, K, (294, 504), "extend")
        self.assertGreater(preview.shape[1], poses.shape[1])
        torch.testing.assert_close(preview[:, 80], poses[:, 40], atol=2e-3, rtol=0)

    def test_off_center_and_narrow_field_of_view(self):
        K = torch.tensor([[1e4, 0., .25], [0., 1., .5], [0., 0., 1.]], dtype=torch.float64)
        pixels = _pixel_intrinsics(K, (100, 200), device=torch.device("cpu"))
        torch.testing.assert_close(pixels[0], torch.tensor([2e6, 0., 50.]))
        self.assertEqual(K[0, 2], .25)

    def test_processed_canvas_preserves_square_pixels(self):
        K = torch.tensor([[500., 0., 252.], [0., 500., 147.], [0., 0., 1.]])
        shape = (294, 504)
        _, normalized = _render_cameras(torch.eye(4)[None, None], K[None, None], shape, "original")
        native = _pixel_intrinsics(normalized[0, 0], shape)
        torch.testing.assert_close(native, K)
        self.assertAlmostEqual(float(native[1, 1] / native[0, 0]), 1.0, places=6)

    def test_lpips_resizes_space_without_truncating_time(self):
        frames = torch.linspace(0, 1, 81)[:, None, None, None]
        rendered = frames.expand(-1, 3, 8, 8)
        reference = frames.expand(-1, 3, 6, 10)
        actual, expected = _lpips_inputs(rendered, reference)
        torch.testing.assert_close(actual, expected)
        with self.assertRaisesRegex(ValueError, "per input frame"):
            _lpips_inputs(rendered.repeat(3, 1, 1, 1), reference)
