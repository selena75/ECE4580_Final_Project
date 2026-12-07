# TODO: delete before submitting

import unittest

import numpy as np
from scipy import ndimage as ndi

from extension_c import (
    _build_klt_seed_pair_data,
    pyramidal_lucas_kanade,
    track_stage2_keypoints,
)


class PyramidalLucasKanadeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.base = ndi.gaussian_filter(
            rng.normal(size=(128, 160)), sigma=1.2
        )
        self.frames = [
            ndi.shift(self.base, (2 * index, 4 * index), order=1, mode="constant")
            for index in range(3)
        ]
        y, x = np.mgrid[15:115:10, 15:145:10]
        self.points = np.column_stack((x.ravel(), y.ravel()))
        self.keypoints = [
            self.points + (4 * index, 2 * index)
            for index in range(len(self.frames))
        ]

    def test_recovers_translation_at_coarse_to_fine_levels(self):
        u, v, reliable = pyramidal_lucas_kanade(
            self.frames[0],
            self.frames[1],
            levels=3,
            win_sigma=3,
            eig_min=1e-5,
        )
        region = np.zeros_like(reliable)
        region[20:-20, 20:-20] = True
        valid = reliable & region

        self.assertGreater(valid.sum(), 100)
        self.assertAlmostEqual(float(np.median(u[valid])), 4.0, delta=0.25)
        self.assertAlmostEqual(float(np.median(v[valid])), 2.0, delta=0.25)

    def test_keypoint_links_compose_into_multi_frame_tracks(self):
        pairs, diagnostics, summary = track_stage2_keypoints(
            self.frames,
            self.keypoints,
            levels=3,
            win_sigma=3,
            eig_min=1e-5,
            max_link_distance=6.0,
        )
        matches = {(pair["i"], pair["j"]): pair["matches"] for pair in pairs}

        self.assertGreater(len(matches[(0, 1)]), 100)
        self.assertGreater(len(matches[(0, 2)]), 100)
        self.assertEqual(len(diagnostics), 2)
        self.assertGreater(summary["mean_track_length"], 2.9)
        for pair_matches in matches.values():
            np.testing.assert_array_equal(
                pair_matches[:, 0], pair_matches[:, 1]
            )


class KLTSeedPairDataTests(unittest.TestCase):
    def test_seed_pair_data_excludes_descriptor_matches(self):
        points = np.zeros((2, 2))
        stage2_data = {
            "SIFT": [
                dict(i=0, j=1, points1=points, points2=points, matches=[[0, 1]]),
                dict(i=1, j=2, points1=points, points2=points, matches=[[1, 0]]),
            ],
            "ORB": [
                dict(i=0, j=1, points1=points, points2=points, matches=[[1, 0]]),
                dict(i=1, j=2, points1=points, points2=points, matches=[[0, 1]]),
            ],
        }
        tracked = [
            dict(i=0, j=1, matches=np.array([[1, 1]])),
            dict(i=1, j=2, matches=np.array([[0, 0]])),
            dict(i=0, j=2, matches=np.array([[1, 1]])),
        ]

        result = _build_klt_seed_pair_data(stage2_data, "SIFT", tracked)

        np.testing.assert_array_equal(
            result["SIFT"][0]["matches"], np.array([[1, 1]])
        )
        np.testing.assert_array_equal(
            result["SIFT"][1]["matches"], np.array([[0, 0]])
        )
        self.assertEqual(result["ORB"][0]["matches"].shape, (0, 2))
        self.assertEqual(result["ORB"][1]["matches"].shape, (0, 2))


if __name__ == "__main__":
    unittest.main()
