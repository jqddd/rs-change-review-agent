"""M3 regression tests. Run with the scene_review environment."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from PIL import Image

from mcp_services.scene_review.geometry_server import (
    alignment_inspect_with_local_motion, alignment_verify_rigid, phase_evidence, rigid_evidence,
)
from scripts.prepare_scene_m3_retry import propose


def classify(phase, rigid):
    # Used only in crop arithmetic tests. Actual integration uses Scene C's _classify.
    from types import SimpleNamespace
    if phase["status"] == "misaligned" and rigid["status"] == "misaligned":
        return SimpleNamespace(value="misaligned"), "shift"
    if rigid["status"] == "aligned" and phase["status"] == "aligned":
        return SimpleNamespace(value="verified"), "identity"
    return SimpleNamespace(value="unknown"), "unknown"


class GeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent = np.random.default_rng(313).integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
        cls.a = cv2.cvtColor(cls.parent[:256, :256], cv2.COLOR_RGB2GRAY).astype(np.float32)

    def test_identity_support(self):
        r = rigid_evidence(self.a, self.a)
        self.assertEqual(r["status"], "aligned")
        self.assertEqual(r["quadrants"], 4)
        self.assertGreaterEqual(min(r["hulls"]), .25)
        self.assertEqual(len(r["anchors"]), r["inliers"])
        self.assertLessEqual(max(r["corner_displacements"]), 1)

    def test_light_change_and_occlusion(self):
        b = self.a*.72+22
        b[60:132, 80:120] = 44
        self.assertEqual(rigid_evidence(self.a, b)["status"], "aligned")

    def test_sign_and_offset(self):
        for x, y in ((-2, 0), (4, -3), (1, -1)):
            b = np.roll(self.a, (y, x), axis=(0, 1))
            result = rigid_evidence(self.a, b)
            self.assertEqual(result["status"], "misaligned")
            np.testing.assert_allclose(result["translation"], [x, y], atol=.1)

    def test_local_shift_veto(self):
        b = self.a.copy()
        b[:128, :128] = np.roll(b[:128, :128], 5, axis=1)
        self.assertEqual(phase_evidence(self.a, b)["status"], "refused")
        self.assertEqual(rigid_evidence(self.a, b)["local_motion_check"]["status"], "conflict")

    def test_ambiguous(self):
        for a in (np.zeros_like(self.a), np.tile(self.a[:32, :32], (8, 8))):
            self.assertEqual(rigid_evidence(a, a)["status"], "unknown")

    def test_unrelated(self):
        self.assertNotEqual(rigid_evidence(self.a, self.a[::-1])["status"], "aligned")

    def test_coverage(self):
        a = self.a.copy()
        a[:, 110:] = 10
        self.assertEqual(rigid_evidence(a, a)["status"], "unknown")

    def test_binding(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp).resolve()/"input.png"
            Image.fromarray(self.parent[:256, :256]).save(p)
            phase = alignment_inspect_with_local_motion(str(p), str(p))
            rigid = alignment_verify_rigid(str(p), str(p))
            self.assertEqual(phase["input_metadata"]["image_before"], rigid["inputs"]["before"])
            self.assertEqual(rigid["inputs"]["after"]["sha256"], sha256(p.read_bytes()).hexdigest())
            Image.new("L", (256, 256)).save(p)
            with self.assertRaises(ValueError):
                alignment_verify_rigid(str(p), str(p))
            with self.assertRaises(ValueError):
                alignment_verify_rigid("image.png", str(p))

    def test_retry_uses_true_pixels(self):
        b = np.roll(self.parent, (2, -5), axis=(0, 1))
        r, pair = propose(self.parent, b, 384, 384, classify)
        self.assertEqual(r["after_window"], [379, 386, 256, 256])
        np.testing.assert_array_equal(*pair)

    def test_missing_border(self):
        b = np.roll(self.parent, -4, axis=1)
        r, pair = propose(self.parent, b, 0, 384, classify)
        self.assertIsNone(pair)
        self.assertEqual(r["reason"], "missing_real_border_pixels")

    def test_no_retry_on_identity(self):
        r, pair = propose(self.parent, self.parent, 0, 0, classify)
        self.assertIsNone(pair)
        self.assertFalse(r["accepted"])
