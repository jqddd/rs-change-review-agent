"""M3 controls, postconditions and artifact binding. No weights or network."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, PngImagePlugin

from agent_framework.m3_window import TOOL, _require_verified, digest, prepare_window
from algorithms.registration.structural import IMPLEMENTATION, gray, inspect, inspect_phase
from algorithms.registration.target import evaluate, load_rgb, propose, windows
from mcp_services.scene_review.geometry_server import (
    alignment_inspect_with_local_motion, alignment_verify_rigid,
)
from mcp_services.scene_review.server import alignment
from scripts.replay_scene_m3_manifest import audit_points, run

cv2.setNumThreads(1)


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(168)
        noise = rng.integers(0, 256, (384, 384, 3), dtype=np.uint8)
        cls.a = cv2.GaussianBlur(noise, (3, 3), .7)
        cls.b = np.roll(cls.a, (-3, 5), axis=(0, 1))

    def test_identity_without_repair(self):
        r, pair = evaluate(self.a, self.a, 0, 0, allow_repair=True)
        self.assertTrue(r["accepted"])
        self.assertFalse(r["repaired"])
        self.assertNotIn("recheck", r)
        np.testing.assert_array_equal(pair[0], pair[1])

    def test_shift_requires_permission_and_true_pixels(self):
        unapproved, pair = evaluate(self.a, self.b, 64, 64, allow_repair=False)
        self.assertEqual(unapproved["status"], "misaligned")
        self.assertIsNone(pair)
        self.assertNotIn("recheck", unapproved)
        approved, pair = evaluate(self.a, self.b, 64, 64, allow_repair=True)
        self.assertTrue(approved["repaired"])
        self.assertEqual(approved["repair"]["sampling_offset"], [5, -3])
        self.assertEqual(approved["repair"]["sampling"], "integer_crop")
        self.assertEqual(approved["recheck"]["rigid"]["quadrants"], 4)
        np.testing.assert_array_equal(pair[0], self.a[64:320, 64:320])
        np.testing.assert_array_equal(pair[1], self.b[61:317, 69:325])
        np.testing.assert_array_equal(pair[0], pair[1])

    def test_no_valid_border(self):
        a, b = windows(self.a, self.b, 64, 64)
        r, pair = evaluate(a, b, 0, 0, allow_repair=True)
        self.assertEqual(r["reason"], "missing_real_border_pixels")
        self.assertIsNone(pair)
        self.assertNotIn("recheck", r)

    def test_non_integer_sampling(self):
        affine = np.array([[1., 0., 3.5], [0., 1., -2.5]])
        second = cv2.warpAffine(self.a, affine, (384, 384))
        r, pair = evaluate(self.a, second, 64, 64, allow_repair=True)
        self.assertTrue(r["accepted"], r["reason"])
        self.assertEqual(r["repair"]["sampling"], "bilinear")
        np.testing.assert_allclose(r["repair"]["sampling_offset"], [3.5, -2.5], atol=.2)
        np.testing.assert_array_equal(pair[0], self.a[64:320, 64:320])

    def test_weak_and_conflicting_inputs(self):
        image = self.a[:256, :256]
        periodic = np.tile(image[:32, :32], (8, 8, 1))
        constant = np.full_like(image, 136)
        for a, b in ((periodic, periodic), (constant, constant), (image, image[::-1]),
                     (image, np.roll(image, 25, axis=1))):
            r, pair = evaluate(a, b, 0, 0, allow_repair=True)
            self.assertFalse(r["accepted"])
            self.assertIsNone(pair)

    def test_random_local_motion_after_exposure_change(self):
        rng = np.random.default_rng(229)
        src = self.a[:256, :256]
        mapped = (.72*src + 28).round().astype(np.uint8)
        shifted = np.roll(mapped, (-2, 5), axis=(0, 1))
        for side in (32, 48, 64, 96, 128):
            x, y = rng.integers(0, 257-side, size=2)
            area = np.s_[y:y+side, x:x+side]
            b = mapped.copy()
            b[area] = shifted[area]
            outcome = inspect(gray(src), gray(b))
            self.assertFalse(outcome["alignment_verified"], side)

    def test_local_photometric_change_can_pass(self):
        src = self.a[:256, :256]
        b = (.75*src+28).round().astype(np.uint8)
        b[62:125, 118:173] = [77, 34, 130]
        self.assertTrue(inspect(gray(src), gray(b))["alignment_verified"])

    def test_quadrants_resolve_sparse_measurements_but_not_conflicts(self):
        a, b = (gray(t) for t in windows(self.a, self.b, 64, 64))
        single = dict(dx=5., dy=-3., response=.95)
        phase = dict(global_phase=single, tiles=[single], reason="localized_phase_displacement",
                     status="refused", local_motion_check={"status": "conflict"})
        with patch("algorithms.registration.structural.phase_evidence", return_value=deepcopy(phase)):
            result = inspect_phase(a, b)
        self.assertEqual(result["status"], "misaligned")
        self.assertEqual(len(result["proposal"]["quadrant_phase"]), 4)
        self.assertEqual(result["raw_phase_status"], "refused")
        for veto in (dict(reason="conflicting_local_displacement"),
                     dict(tiles=[single, dict(dx=0, dy=0, response=.8)])):
            with patch("algorithms.registration.structural.phase_evidence", return_value={**phase, **veto}):
                self.assertEqual(inspect_phase(a, b)["status"], "refused")

    def test_shift_limit_nontranslation_and_invalid_targets(self):
        common = dict(implementation=IMPLEMENTATION, status="misaligned")
        phase = dict(common, proposal=dict(eligible=True, reason="corroborated_translation",
                                           sampling_offset=[4, 2]))
        for rigid in (dict(common, rotation_degrees=1., translation=[4, 2]),
                      dict(common, local_motion_check={"status": "conflict"}),
                      {"status": "unknown", "implementation": "unrelated"}):
            self.assertIsNone(propose(self.a, 64, 64, phase, rigid)[1])
        for dx in (0, float("nan"), 15, "2"):
            phase["proposal"]["sampling_offset"] = [dx, 0]
            with self.assertRaises(ValueError):
                propose(self.a, 64, 64, phase, dict(implementation=IMPLEMENTATION, status="unknown"))
        for x, y in ((-1, 0), (0, -1), (129, 0), (True, 0), (0, 2.5)):
            with self.assertRaises(ValueError):
                windows(self.a, self.b, x, y)
        with self.assertRaises(ValueError):
            evaluate(self.a, self.b, 64, 64, allow_repair="true")

    def test_failed_recheck_never_releases_candidate(self):
        a, b = windows(self.a, self.b, 64, 64)
        initial = inspect(gray(a), gray(b))
        failed = dict(status="unknown", alignment_verified=False)
        with patch("algorithms.registration.target.inspect", side_effect=[initial, failed]) as check:
            r, pair = evaluate(self.a, self.b, 64, 64, allow_repair=True)
        self.assertEqual(check.call_count, 2)
        self.assertIsNone(pair)
        self.assertEqual(r["reason"], "registration_recheck_failed")
        self.assertFalse(r["repaired"])

    def test_grid_metadata_and_hash_binding(self):
        with TemporaryDirectory() as folder:
            path = Path(folder).resolve()/"a.png"
            Image.fromarray(self.a).save(path)
            self.assertEqual(load_rgb(path)[1], digest(path))
            with self.assertRaises(ValueError):
                load_rgb(path, "0"*64)
            info = PngImagePlugin.PngInfo()
            info.add_text("NoData_mask", "validity.png")
            Image.fromarray(self.a).save(path, pnginfo=info)
            with self.assertRaises(ValueError):
                load_rgb(path)
            Image.fromarray(self.a).save(path)
            path.with_suffix(".pgw").write_text("1")
            with self.assertRaises(ValueError):
                load_rgb(path)

    def test_mcp_evidence_and_tamper(self):
        with TemporaryDirectory() as folder:
            out = Path(folder).resolve()
            images = {}
            for k, image in (("before", self.a), ("after", self.b)):
                path = out/f"{k}.png"
                Image.fromarray(image).save(path)
                images["image_"+k] = str(path)
            result = alignment(**images, output_dir=str(out), target_x=64, target_y=64, allow_repair=True)
            artifacts = [dict(path=a["path"], sha256=digest(a["path"])) for a in result.artifacts]
            row = dict(ok=True, tool=TOOL, result=result.model_dump(), verified_artifacts=artifacts)
            def invoke(tool, arguments):
                self.assertEqual(tool, TOOL)
                self.assertTrue(arguments["allow_repair"])
                return row
            pair, rec = prepare_window(invoke, images, (64, 64), out, allow_repair=True)
            self.assertTrue(rec["repaired"])
            self.assertEqual(rec["reference_grid"], "T1")
            self.assertIs(rec["detection_gain_verified"], False)
            self.assertTrue(any("resampled" in text for text in result.warnings))
            proof = json.loads(Path(rec["receipt"]).read_bytes())
            for key, value in (("residuals", [2.]), ("inliers", 2), ("hulls", [1., .249])):
                changed = deepcopy(proof)
                changed["recheck"]["rigid"][key] = value
                with self.assertRaises(ValueError):
                    _require_verified(changed)
            for key, value in (("translation", [.15, .25]), ("hulls", [.9, .9])):
                changed = deepcopy(proof)
                changed["recheck"]["rigid"][key] = value
                with self.assertRaises(ValueError):
                    _require_verified(changed)
            for key, value in (("x", -1), ("dx", .25), ("dy", True)):
                changed = deepcopy(proof)
                changed["recheck"]["rigid"]["anchors"][0][key] = value
                with self.assertRaises(ValueError):
                    _require_verified(changed)
            proof["repair"]["sampling_offset"][1] += .5
            with self.assertRaises(ValueError):
                _require_verified(proof)
            with self.assertRaises(ValueError):
                prepare_window(lambda *args: row, images, (64, 64), out)
            phase = alignment_inspect_with_local_motion(pair["image_before"], pair["image_after"])
            rigid = alignment_verify_rigid(pair["image_before"], pair["image_after"])
            self.assertEqual(phase["input_metadata"]["image_before"]["sha256"], rec["verified_sha256"][0])
            self.assertEqual(rigid["inputs"]["after"]["sha256"], rec["verified_sha256"][1])
            self.assertEqual(rigid["status"], "aligned")
            with self.assertRaises(ValueError):
                prepare_window(invoke, images, (63, 64), out, allow_repair=True)
            Path(pair["image_after"]).write_bytes(b"replaced")
            with self.assertRaises(ValueError):
                prepare_window(invoke, images, (64, 64), out, allow_repair=True)

    def test_quality_veto_after_translation(self):
        with TemporaryDirectory() as folder:
            out = Path(folder).resolve()
            a, b = out/"a.png", out/"b.png"
            Image.fromarray(self.a).save(a)
            Image.fromarray(self.b).save(b)
            with patch("mcp_services.scene_review.server._quality_gate",
                       side_effect=[([], False), (["after.low_texture_or_constant"], True)]):
                r = alignment(str(a), str(b), str(out), 64, 64, True)
            self.assertFalse(r.diagnostics["accepted"])
            self.assertEqual(r.diagnostics["reason"], "repair_quality_gate_failed")
            self.assertFalse(any(a["kind"].startswith("verified_") for a in r.artifacts))

    def test_point_audit_is_held_out_and_flags_disagreement(self):
        with TemporaryDirectory() as folder:
            out = Path(folder).resolve()
            a, b = out/"a.png", out/"b.png"
            Image.fromarray(self.a).save(a)
            Image.fromarray(self.b).save(b)
            points = [[x, y, x+5, y-3] for x in (24, 230) for y in (25, 122, 231)]
            ref = dict(frame="target_local_pixel_centres", source="controlled", points=points)
            row = dict(id="fixed", domain="test", before="a.png", after="b.png",
                       before_sha256=digest(a), after_sha256=digest(b), target=[64, 64, 256, 256])
            wrong = deepcopy(ref)
            wrong["points"][0][2] += 4
            jobs = [dict(row, reference=ref), dict(row, id="wrong", reference=wrong),
                    dict(row, id="missing", after_sha256="0"*64)]
            path = out/"windows.json"
            path.write_text(json.dumps(dict(schema="scene_m3_windows_v1", windows=jobs)))
            result = run(path, out/"audit", allow_repair=True)
            self.assertEqual(result["total"], 3)
            self.assertEqual(result["accepted"], 2)
            self.assertEqual(result["statuses"]["invalid"], 1)
            self.assertEqual(result["failed_point_audit"], 1)
            self.assertEqual((out/"audit/case-0000.json").read_bytes(), (out/"audit/case-0001.json").read_bytes())
            with self.assertRaises(ValueError):
                audit_points(dict(ref, points=points[:4]), [0, 0])
            with self.assertRaises(ValueError):
                audit_points(dict(ref, points=points[:3]*2), [0, 0])


if __name__ == "__main__":
    unittest.main()
