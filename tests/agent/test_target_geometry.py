"""Regression for native crop coordinates and the support passed to detection."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_framework.target_geometry import geometry, sample_target


class TargetSamplingTest(unittest.TestCase):
    def test_native_crop_and_directional_support(self):
        try:
            import cv2  # noqa: F401 - the registration runtime supplies OpenCV.
            import numpy as np
        except ImportError:
            self.skipTest("requires the quality/registration runtime")
        image = np.random.default_rng(31).integers(0, 256, (300, 330, 3), dtype=np.uint8)
        view, support, _ = sample_target(image, 18, 14, 3, -2)
        self.assertTrue(np.array_equal(view, image[12:268, 21:277]))
        self.assertTrue(support.all())
        view, support, _ = sample_target(image, 0, 0, -1, -.25)
        self.assertFalse(support[:, 0].any())
        self.assertFalse(support[0, :].any())
        self.assertTrue(support[1:, 1:].all())
        self.assertFalse(view[~support].any())

    def test_fallback_stops_keep_actual_attempts_and_distinct_reasons(self):
        try:
            import cv2  # noqa: F401
            from PIL import Image
        except ImportError:
            self.skipTest("requires the quality/registration runtime")
        rejected = {"tool": "minima", "status": "rejected", "reason": "weak_support"}
        timeout = {"tool": "minima", "status": "timeout", "reason": "90s_limit"}
        error = {"tool": "minima", "status": "error", "reason": "ModuleNotFoundError: missing optional dependency"}
        roma = {"tool": "roma", "status": "rejected", "reason": "no_supported_translation"}
        accepted = {"tool": "minima", "status": "accepted", "reason": "translation_candidate", "dy": 0}
        cases = [
            ([rejected, roma], "bounded_tools_exhausted_without_supported_translation"),
            ([timeout, roma], "fallback_tool_execution_incomplete"),
            ([error, roma], "fallback_tool_execution_incomplete"),
            ([{**accepted, "dx": float("nan")}], "invalid_proposed_translation"),
            ([{**accepted, "dx": float("inf")}], "invalid_proposed_translation"),
            ([{**accepted, "dx": 24.01}], "proposed_translation_outside_supported_bounds"),
        ]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "source.png"
            Image.new("RGB", (256, 256)).save(src)
            for i, (attempts, reason) in enumerate(cases):
                with self.subTest(reason=reason):
                    folder = root / str(i)
                    folder.mkdir()
                    with patch("algorithms.registration.inference.AlignmentInspector.inspect",
                               return_value={"status": "unknown", "reason": "insufficient_texture"}), \
                         patch("agent_framework.target_geometry.run_fallback", side_effect=attempts) as fallback, \
                         patch("agent_framework.target_geometry.sample_target") as sample:
                        result = geometry(src, src, [0, 0, 256, 256], folder)
                    self.assertEqual(result["reason"], reason)
                    self.assertEqual(result["status"], "stopped")
                    self.assertEqual(result["valid_pixels"], 0)
                    self.assertEqual(fallback.call_count, len(attempts))
                    sample.assert_not_called()
                    self.assertEqual([(r["status"], r["reason"]) for r in result["attempts"][1:]],
                                     [(r["status"], r["reason"]) for r in attempts])
                    json.dumps(result, allow_nan=False)
