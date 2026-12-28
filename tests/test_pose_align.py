import unittest

import numpy as np
import torch
from evo.core.geometry import GeometryException

from reward_server.depth_anything_3.utils.pose_align import (
    align_poses_umeyama,
    batch_apply_alignment_to_ext,
)


class PoseAlignmentTest(unittest.TestCase):
    def test_batch_identity_preserves_all_views(self):
        ext = torch.eye(4).repeat(1, 5, 1, 1)
        ext[0, :, 0, 3] = torch.arange(5)
        for rows in (3, 4):
            with self.subTest(rows=rows):
                views = ext[..., :rows, :]
                aligned = batch_apply_alignment_to_ext(
                    torch.eye(3)[None], torch.zeros(1, 3), torch.ones(1), views
                )
                torch.testing.assert_close(aligned, views)

    def test_ransac_keeps_best_consensus(self):
        ref = np.tile(np.eye(4), (6, 1, 1))
        ref[:, :2, 3] = [[0, 0], [1, 0], [2, 0], [3, 0], [3, 1], [3, 2]]
        est = ref.copy()
        est[4:, :2, 3] = [[2, 1], [1, 2]]
        cases = [
            ("full fit beats sample", 9, 0.45, slice(None)),
            ("collinear inliers", 14, 0.36, [3, 0, 4]),
            ("refit loses an inlier", 10, 0.62, [1, 4, 3]),
            ("refit improves mean error", 10, 0.70, [0, 1, 2, 3, 4]),
        ]
        for case, seed, threshold, fit_indices in cases:
            with self.subTest(case=case):
                expected = align_poses_umeyama(ref[fit_indices], est[fit_indices])
                result = align_poses_umeyama(
                    ref, est,
                    ransac=True, inlier_thresh=threshold, ransac_max_iters=1, random_state=seed,
                )
                for actual, target in zip(result, expected):
                    np.testing.assert_allclose(actual, target, atol=1e-6)

    def test_unobservable_initial_fit_still_fails(self):
        line = np.tile(np.eye(4), (6, 1, 1))
        line[:, 0, 3] = np.arange(6)
        with self.assertRaises(GeometryException):
            align_poses_umeyama(line, line, ransac=True)
