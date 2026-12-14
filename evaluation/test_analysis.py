"""Check complementarity direction and independent mask/GT verification on CPU."""
import unittest

import numpy as np

from .analyze import pair_diagnostics, table, verify_confusions


class AnalysisTests(unittest.TestCase):
    def test_pair_corrections_do_not_hide_new_false_positives(self):
        truth = np.asarray([[[1, 1, 0, 0]]], bool)
        a = np.asarray([[[1, 0, 1, 0]]], bool)
        b = np.asarray([[[0, 1, 1, 1]]], bool)
        rows_a = [dict(building_pixels=2, iou=1/3, fp=1)]
        rows_b = [dict(building_pixels=2, iou=1/4, fp=2)]
        result, disagreement = pair_diagnostics("a", "b", a, b, truth, rows_a, rows_b)
        self.assertEqual(result["b_corrects_a_fn_pixels"], 1)
        self.assertEqual(result["b_adds_fp_pixels"], 1)
        self.assertEqual(result["a_corrects_b_fn_pixels"], 1)
        self.assertEqual(result["a_adds_fp_pixels"], 0)
        self.assertEqual(result["shared_fp_pixels"], 1)
        self.assertEqual(result["shared_fn_pixels"], 0)
        self.assertEqual(disagreement, [3])
        self.assertEqual(result["fixed_union_diagnostic"]["iou"], .5)
        self.assertEqual(result["fixed_intersection_diagnostic"]["iou"], 0)
        self.assertEqual(result["positive_image_iou_wins"], dict(a=1, b=0, ties=0))

    def test_negative_ties_do_not_count_as_wins(self):
        zero = np.zeros((1, 2, 2), bool)
        rows = [dict(building_pixels=0, iou=None, fp=0)]
        result, _ = pair_diagnostics("a", "b", zero, zero, zero, rows, rows)
        self.assertEqual(result["negative_image_fewer_fp_wins"], dict(a=0, b=0, ties=1))
        self.assertIsNone(result["fixed_union_diagnostic"]["iou"])

    def test_recompute_rejects_wrong_gt(self):
        masks = np.asarray([[[True, False]]])
        labels = np.asarray([[[255, 128]]], np.uint8)
        row = dict(name="tile", tp=1, fp=0, fn=0, tn=1)
        verify_confusions([row], masks, labels)
        with self.assertRaises(ValueError):
            verify_confusions([row], masks, np.zeros_like(labels))

    def test_report_escapes_strings(self):
        rendered = table(["<script>"], [["&"]])
        self.assertNotIn("<script>", rendered)
        self.assertIn("&lt;script&gt;", rendered)
        self.assertIn("&amp;", rendered)


if __name__ == "__main__":
    unittest.main()
