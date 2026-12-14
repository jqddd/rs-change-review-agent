import unittest

import numpy as np

from agent_framework.scene_inputs import assess_pair_quality, summarize_window_support


class WindowSupportTests(unittest.TestCase):
    def test_counts_uncovered_valid_pixels_separately_from_unsupported_pixels(self):
        labels = np.array([[0, 1, 255], [255, 255, 0]], dtype=np.uint8)
        support = np.array([[1, 1, 1], [0, 1, 1]], dtype=np.uint8)
        self.assertEqual(summarize_window_support(labels, support), {
            "total_pixels": 6, "joint_valid_pixels": 5, "covered_pixels": 3,
            "uncovered_valid_pixels": 2, "unsupported_pixels": 1, "change_pixels": 1,
        })

    def test_zero_change_and_no_coverage_have_distinct_results(self):
        support = np.ones((2, 3), dtype=bool)
        empty = summarize_window_support(np.zeros((2, 3), dtype=np.uint8), support)
        missing = summarize_window_support(np.full((2, 3), 255, dtype=np.uint8), support)
        self.assertEqual(empty["change_pixels"], 0)
        self.assertIsNone(missing["change_pixels"])
        self.assertEqual((empty["covered_pixels"], missing["covered_pixels"]), (6, 0))

    def test_rejects_outside_support_and_bad_encodings(self):
        labels = np.zeros((2, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "outside joint support"):
            summarize_window_support(labels, np.zeros_like(labels))
        with self.assertRaisesRegex(ValueError, "same nonempty 2-D shape"):
            summarize_window_support(labels, np.ones((3, 2), dtype=bool))
        with self.assertRaisesRegex(ValueError, "restored labels"):
            summarize_window_support(labels + 2, np.ones_like(labels))
        with self.assertRaisesRegex(ValueError, "binary mask"):
            summarize_window_support(labels, np.full_like(labels, 255))


class PairQualityTests(unittest.TestCase):
    def test_known_complete_support_with_clear_measurements_is_normal(self):
        report = assess_pair_quality([], total_pixels=65536, joint_valid_pixels=65536)
        self.assertEqual(report["classification"], "normal")
        self.assertEqual(report["reasons"], [])

    def test_legacy_sharpness_stop_is_reported_as_risk(self):
        flags = ["before.low_laplacian_variance_screening", "pair.before_has_lower_gradient_metrics"]
        report = assess_pair_quality(flags, total_pixels=65536, joint_valid_pixels=65536)
        self.assertEqual(report["classification"], "risk")
        self.assertEqual(report["heuristic_flags"], flags)
        self.assertEqual(report["reasons"], ["heuristic_quality_flags"])

    def test_partial_or_unverified_support_and_missing_measurements_are_risks(self):
        partial = assess_pair_quality([], total_pixels=16, joint_valid_pixels=12)
        self.assertEqual(partial["classification"], "risk")
        self.assertEqual(partial["reasons"], ["partial_joint_support"])
        missing = assess_pair_quality(None, total_pixels=16, joint_valid_pixels=None)
        self.assertEqual(missing["classification"], "risk")
        self.assertEqual(missing["reasons"], ["joint_support_unverified", "quality_measurements_missing"])

    def test_empty_joint_support_is_unusable_even_without_quality_measurements(self):
        report = assess_pair_quality(None, total_pixels=16, joint_valid_pixels=0)
        self.assertEqual(report["classification"], "unusable")
        self.assertIn("no_joint_support", report["reasons"])

    def test_invalid_evidence_is_rejected(self):
        for total, joint, flags in [(0, 0, []), (16, 17, []), (16, True, []), (16, 16, "flag"), (16, 16, [""])]:
            with self.subTest(total=total, joint=joint, flags=flags):
                with self.assertRaises(ValueError):
                    assess_pair_quality(flags, total_pixels=total, joint_valid_pixels=joint)
