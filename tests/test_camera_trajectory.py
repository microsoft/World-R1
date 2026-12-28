import unittest

import numpy as np
import torch

from flow_grpo.diffusers_patch.camera_trajectory_utils import (
    concatenate_camera_trajectories,
    generate_camera_warped_latents,
    parse_camera_matrix,
    sample_motion_profiles,
)


class CameraTrajectoryTest(unittest.TestCase):
    def test_orbit_keeps_a_fixed_point_in_front(self):
        for name, sign in (("orbit_left", 1), ("orbit_right", -1)):
            with self.subTest(name=name):
                radius = sample_motion_profiles([name])[0]["orbit_radius"]
                frames = concatenate_camera_trajectories([name], start_position=[0, 0, 0])
                poses = np.stack([parse_camera_matrix(m) for m in frames.values()])
                np.testing.assert_array_equal(poses[0], np.eye(4))
                self.assertGreater(sign * poses[-1, 0, 3], 0)
                focus = poses[:, :3, 3] + radius * poses[:, :3, 2]
                np.testing.assert_allclose(focus - [0, 0, radius], 0, atol=1e-3)

    def test_temporal_padding_matches_repeating_the_last_pose(self):
        trajectory = concatenate_camera_trajectories(["pan_left"], frames_per_trajectory=6)
        for mode in ("nearest", "blend"):
            with self.subTest(mode=mode):
                def generate(n):
                    torch.manual_seed(12)
                    return generate_camera_warped_latents(
                        trajectory, height=32, width=32, num_frames=n, flow_scale=2,
                        temporal_compression=4, noise_downtemp_interp=mode, device="cpu",
                    )

                actual = generate(6)
                self.assertEqual(actual.shape, (1, 16, 3, 4, 4))
                torch.testing.assert_close(actual, generate(9))
