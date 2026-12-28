import unittest

import numpy as np

from flow_grpo.diffusers_patch.camera_trajectory_utils import (
    TrajectoryGenerator,
    concatenate_camera_trajectories,
)
from reward_server.depth_anything_3.specs import Prediction
from reward_server.reward_3d_backend import Reward3DBackend


class CameraRewardTest(unittest.TestCase):
    def setUp(self):
        self.backend = Reward3DBackend.__new__(Reward3DBackend)

    def score(self, poses, target):
        prediction = Prediction(depth=None, is_metric=0, extrinsics=np.linalg.inv(poses)[:, :3])
        return self.backend._compute_camera_motion_score(prediction, target)

    def test_pan_keeps_its_center_and_prefers_no_drift(self):
        rotate = TrajectoryGenerator([0, 0, 0]).get_rotation_y_matrix
        for name, angle in (("pan_left", -14), ("pan_right", 14)):
            target = concatenate_camera_trajectories([name])
            for n in (2, 9, 12, 81):
                with self.subTest(name=name, n=n):
                    frames = self.backend._select_frame_indices(81, n)
                    poses = np.stack([rotate(angle * i / 80) for i in frames])
                    good, _, relative = self.score(poses, target)
                    np.testing.assert_array_equal(relative[:, :3, 3], 0)
                    poses[-1, 0, 3] = -0.002
                    self.assertGreater(good, self.score(poses, target)[0])

    def test_rotation_angles(self):
        target = concatenate_camera_trajectories(["pan_left"])
        poses = self.backend._extract_target_camera_poses(target, 81)
        self.assertAlmostEqual(self.backend._total_rotation_deg(poses), 14, places=4)
        for r in poses[:, :3, :3]:
            self.assertAlmostEqual(self.backend._rotation_geodesic_deg(r, r), 0, places=6)
        for angle in (0.001, 90, 180):
            r = TrajectoryGenerator([0, 0, 0]).get_rotation_y_matrix(angle)
            self.assertAlmostEqual(self.backend._rotation_geodesic_deg(np.eye(3), r[:3, :3]), angle)

    def test_pan_from_rotated_start_has_zero_relative_centers(self):
        target = concatenate_camera_trajectories(["pan_right", "pan_left"])
        poses = self.backend._extract_target_camera_poses(target, len(target))[81:]
        relative = self.backend._align_pose_sequence_to_first(poses)
        np.testing.assert_array_equal(relative[:, :3, 3], 0)

    def test_translation_and_short_inputs(self):
        target = concatenate_camera_trajectories(["push_in"])
        poses = self.backend._extract_target_camera_poses(target, 5)
        self.assertAlmostEqual(self.score(poses, target)[0], 1)
        self.assertEqual(self.score(poses[:1], target), (0.0, None, None))
        self.assertEqual(self.score(poses, None), (0.0, None, None))
