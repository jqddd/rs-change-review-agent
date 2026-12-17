"""Development controls for the bounded target verifier, independent of acceptance imagery."""
import copy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from agent_framework.target_geometry import geometry, hard_conflict, target_identity
from agent_framework.target_landmarks import METHOD, comparison, measure, measured_identity


class TargetLandmarkTests(unittest.TestCase):
    def test_feature_control_with_seasonal_appearance_and_changed_fixed_sites(self):
        try:
            import cv2  # noqa: F401 - the registration runtime supplies OpenCV.
        except ImportError:
            self.skipTest("requires the quality/registration runtime")
        rng = np.random.default_rng(154)
        image = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
        later = (image * .75 + 27).astype(np.uint8)
        for cy in (32, 96, 160, 224):
            for cx in (32, 96, 160, 224):
                later[cy-18:cy+18, cx-18:cx+18] = rng.integers(0, 256, (36, 36, 3), dtype=np.uint8)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            t1, t2 = folder / "a.png", folder / "b.png"
            Image.fromarray(image).save(t1)
            Image.fromarray(later).save(t2)
            result = geometry(t1, t2, [0, 0, 256, 256], folder)
            proof = result["independent"]
            self.assertEqual(result["status"], "ready", result["reason"])
            self.assertEqual(proof["method"], METHOD)
            self.assertEqual(result["repair_count"], 0)
            self.assertTrue(target_identity(result, proof["inputs"]))
            for field, value in (("valid_mask_sha256", "other"), ("target_xywh", [1, 0, 256, 256])):
                changed = copy.deepcopy(result)
                changed[field] = value
                self.assertFalse(target_identity(changed, proof["inputs"]))
            changed = copy.deepcopy(result)
            changed["independent"]["anchors"][0]["dx"] = 3
            self.assertFalse(target_identity(changed, proof["inputs"]))
            self.assertEqual(proof["inputs"]["after"]["sha256"], sha256(
                Path(result["t2_path"]).read_bytes()).hexdigest())
            changed = copy.deepcopy(result)
            changed["strict_after"]["reason"] = "outside_identity_tolerance"
            self.assertFalse(target_identity(changed, proof["inputs"]))
            Image.fromarray(image).save(result["t2_path"])
            self.assertFalse(target_identity(result, proof["inputs"]))

    def test_parent_translation_requires_paired_improvement_on_real_samples(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("requires the quality/registration runtime")
        rng = np.random.default_rng(193)
        image = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        later = np.roll(image, (-1, 2), axis=(0, 1))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            a, b = folder / "before.png", folder / "after.png"
            Image.fromarray(image).save(a)
            Image.fromarray(later).save(b)
            result = geometry(a, b, [16, 13, 256, 256], folder)
            self.assertEqual(result["status"], "ready", result["reason"])
            self.assertEqual(result["valid_pixels"], 65536)
            self.assertEqual(result["sampling_t1_to_t2_xy"], [2, -1])
            self.assertTrue(result["paired_residuals"]["improved"])
            proof = result["independent"]
            self.assertTrue(target_identity(result, proof["inputs"]))
            changed = copy.deepcopy(result)
            changed["paired_residuals"]["pairs"][0]["before_px"] = 0
            self.assertFalse(target_identity(changed, proof["inputs"]))

            first = Path(result["t1_path"])
            local = image[13:269, 16:272].copy()
            local[131:171, 104:144] = local[131:171, 108:148].copy()
            Image.fromarray(local).save(b)
            self.assertNotEqual(measure(first, b)["status"], "aligned")

    def test_raw_displacement_can_be_repaired_but_an_edge_outlier_stops(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("requires the quality/registration runtime")
        displaced = dict(status="unknown", reason="outside_identity_tolerance",
                         anchors=[dict(x=32, y=32, dx=1.25, dy=0)])
        self.assertTrue(hard_conflict(displaced))
        self.assertFalse(hard_conflict(displaced, [1.25, 0]))
        self.assertTrue(hard_conflict(displaced, [-1.25, 0]))
        rng = np.random.default_rng(624)
        a = rng.normal(128, 33, (512, 512)).clip(0, 255).astype("uint8")
        b = np.roll(a, (-1, 5), (0, 1))
        patch = a[72:120, 328:376].astype(float)
        b[71:119, 337:385] = (patch+rng.normal(0, 33*.76, patch.shape)).clip(0,255).astype("uint8")
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            first, second = folder / "before.png", folder / "after.png"
            Image.fromarray(a).convert("RGB").save(first)
            Image.fromarray(b).convert("RGB").save(second)
            result = geometry(first, second, [256, 0, 256, 256], folder)
            self.assertEqual(result["status"], "stopped")
            self.assertEqual(result["reason"], "original_control_points_conflict_with_proposed_translation")
            self.assertLess(result["strict_before"]["inliers"], len(result["strict_before"]["anchors"]))

    def test_local_conflict_and_missing_controls_are_not_voted_away(self):
        controls = [dict(x=x, y=y, dx=.1, dy=0) for x in (32, 96, 160, 224)
                    for y in (32, 96, 160, 224)]
        self.assertTrue(measured_identity(controls)[0])
        conflicting = controls[:-1] + [dict(controls[-1], dx=3.)]
        self.assertFalse(measured_identity(conflicting)[0])
        before = [dict(p, dy=2) for p in controls]
        self.assertTrue(comparison(before, controls)["improved"])
        self.assertFalse(comparison(controls, before)["improved"])
        self.assertFalse(comparison(before[:5], controls)["improved"])
        localized = [p for p in before if p["x"] < 128]
        self.assertFalse(comparison(localized, controls)["improved"])
