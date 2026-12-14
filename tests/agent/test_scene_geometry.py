"""Exercise the local Scene C geometry decision without models or MCP."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from agent_framework.scene_geometry import (
    Candidate, Correspondence, GeometryCheck, GeometryRoute, GeometryStatus,
    GridStatus, InputSupport, RepairEvidence, SourceEvidence, adjudicate_geometry,
    bind_file, bind_pair, legacy_geometry_status,
)


class SceneGeometryTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.before = self.picture("before.png", 0)
        self.after = self.picture("after.png", 10)
        self.corrected = self.picture("corrected.png", 15)
        self.target = (1, 2, 3, 2)
        self.original = bind_pair(self.before, self.after, target=self.target)
        self.repaired = bind_pair(self.before, self.corrected, target=self.target)
        self.full = self.mask("valid.png", [1] * 6)
        self.source = SourceEvidence(self.original, Correspondence.TRUSTED, self.receipt("source"))

    def picture(self, filename, value, size=(8, 8)):
        path = self.root / filename
        Image.new("RGB", size, color=(value, value, value)).save(path)
        return path

    def mask(self, name, pixels, size=(3, 2)):
        path = self.root / name
        image = Image.new("L", size)
        image.putdata(pixels)
        image.save(path)
        return bind_file(path)

    def receipt(self, name):
        path = self.root / f"{name}.json"
        path.write_text("{}", encoding="utf-8")
        return bind_file(path)

    def candidate(self, pair, status, valid=None, verified=None):
        check = GeometryCheck(pair, status, self.receipt(pair.after.path.stem), verified)
        return Candidate(InputSupport(pair, GridStatus.COMPARABLE, True, valid or self.full), check)

    def decide(self, check, **kwargs):
        return adjudicate_geometry(self.original, self.source, check, **kwargs)

    def repair(self, candidate, valid=None):
        return RepairEvidence(self.original, candidate, valid or self.full, self.receipt("repair"))

    def test_verified_positive_does_not_require_dataset_name(self):
        checked = self.candidate(self.original, GeometryStatus.VERIFIED)
        result = adjudicate_geometry(self.original, None, checked)
        self.assertEqual(result.route, GeometryRoute.STRICT_FULL)
        self.assertEqual(result.pair, self.original)
        self.assertEqual(result.covered_pixels, 6)

    def test_zero_displacement_legacy_control_still_needs_independent_evidence(self):
        status = legacy_geometry_status("aligned", "within_noop_tolerance")
        self.assertIs(status, GeometryStatus.UNKNOWN)
        zero = bind_pair(self.before, self.before, target=self.target)
        checked = self.candidate(zero, status)
        result = adjudicate_geometry(zero, None, checked)
        self.assertEqual(result.reason, "geometry_unknown")
        positive = replace(checked.geometry, status=GeometryStatus.VERIFIED)
        self.assertEqual(adjudicate_geometry(zero, None, replace(checked, geometry=positive)).route,
                         GeometryRoute.STRICT_FULL)

    def test_declaration_cannot_prove_geometry(self):
        checked = self.candidate(self.original, GeometryStatus.UNKNOWN)
        for claim in (False, True):
            forged = replace(checked, geometry=replace(checked.geometry, status=claim))
            self.assertEqual(self.decide(forged).reason, "geometry_receipt_invalid")
            self.assertEqual(self.decide(checked, estimate_authorized=claim).route, GeometryRoute.DIAGNOSIS)

    def test_estimate_requires_explicit_permission_trusted_source_grid_and_quality(self):
        checked = self.candidate(self.original, GeometryStatus.UNKNOWN)
        estimate = dict(estimate_authorized=True, strict_measurement=False)
        result = self.decide(checked, **estimate)
        self.assertEqual(result.route, GeometryRoute.AUTHORIZED_ESTIMATE)
        self.assertEqual(result.pair, self.original)
        self.assertEqual(self.decide(checked, estimate_authorized=1, strict_measurement=False).route,
                         GeometryRoute.DIAGNOSIS)
        self.assertEqual(adjudicate_geometry(self.original, None, checked, **estimate).route,
                         GeometryRoute.DIAGNOSIS)
        for inputs, reason in (
            (replace(checked.inputs, grid=GridStatus.UNKNOWN), "grid_unverified"),
            (replace(checked.inputs, quality_usable=False), "quality_unusable_or_unknown"),
        ):
            self.assertEqual(self.decide(replace(checked, inputs=inputs), **estimate).reason, reason)

    def test_mismatch_and_conflict_veto_estimate_and_pretty_repair(self):
        repair = self.repair(self.candidate(self.repaired, GeometryStatus.VERIFIED))
        for status in (GeometryStatus.MISMATCH, GeometryStatus.CONFLICT):
            with self.subTest(status=status):
                checked = self.candidate(self.original, status)
                result = self.decide(checked, estimate_authorized=True, strict_measurement=False, repair=repair)
                self.assertEqual(result.route, GeometryRoute.DIAGNOSIS)
                self.assertEqual(result.reason, f"geometry_{status}")
        self.assertIs(legacy_geometry_status("refused", "insufficient_overlap"), GeometryStatus.CONFLICT)
        self.assertIs(legacy_geometry_status("unknown", "ecc_disagrees_with_phase_initialization"),
                      GeometryStatus.CONFLICT)
        mismatch = replace(self.source, correspondence=Correspondence.MISMATCH)
        result = adjudicate_geometry(self.original, mismatch, self.candidate(self.original, GeometryStatus.VERIFIED))
        self.assertEqual(result.reason, "source_pair_mismatch")
        shifted = self.candidate(self.original, GeometryStatus.MISALIGNED)
        incomparable = replace(shifted, inputs=replace(shifted.inputs, grid=GridStatus.CONFLICT))
        self.assertEqual(self.decide(incomparable, repair=repair).reason, "grid_conflict")

    def test_known_shift_requires_qualified_repair(self):
        shifted = self.candidate(self.original, legacy_geometry_status("misaligned", "translation_supported"))
        self.assertEqual(self.decide(shifted, estimate_authorized=True, strict_measurement=False).reason,
                         "geometry_misaligned")
        valid = self.mask("warp-valid.png", [1, 1, 0, 1, 1, 0])
        independently_checked = self.mask("landmarks.png", [1, 0, 1, 1, 1, 1])
        checked = self.candidate(self.repaired, GeometryStatus.VERIFIED, verified=independently_checked)
        result = self.decide(shifted, repair=self.repair(checked, valid))
        self.assertEqual(result.route, GeometryRoute.STRICT_PARTIAL)
        self.assertEqual(result.pair, self.repaired)
        self.assertEqual(result.support, bytes([1, 0, 0, 1, 1, 0]))

    def test_repair_conflict_does_not_fall_through_to_estimate(self):
        checked = self.candidate(self.original, GeometryStatus.UNKNOWN)
        repair = self.repair(self.candidate(self.repaired, GeometryStatus.CONFLICT))
        result = self.decide(checked, repair=repair, estimate_authorized=True, strict_measurement=False)
        self.assertEqual(result.reason, "geometry_conflict")
        self.assertEqual(result.route, GeometryRoute.DIAGNOSIS)

    def test_repair_cannot_inherit_original_or_different_target_evidence(self):
        original = self.candidate(self.original, GeometryStatus.MISALIGNED)
        changed_target = bind_pair(self.before, self.corrected, target=(0, 0, 3, 2))
        for other in (self.original, changed_target):
            with self.subTest(other=other):
                checked = self.candidate(self.repaired, GeometryStatus.VERIFIED)
                false_binding = replace(checked, geometry=replace(checked.geometry, pair=other))
                result = self.decide(original, repair=self.repair(false_binding))
                self.assertEqual(result.route, GeometryRoute.DIAGNOSIS)
                self.assertEqual(result.repair_reason, "evidence_pair_or_target_mismatch")

    def test_valid_original_retained_if_repair_would_lose_verified_pixels(self):
        original_mask = self.mask("original-support.png", [1, 0, 0, 0, 0, 0])
        repair_mask = self.mask("repair-support.png", [0, 1, 1, 0, 0, 0])
        checked = self.candidate(self.original, GeometryStatus.VERIFIED, valid=original_mask)
        repaired = self.candidate(self.repaired, GeometryStatus.VERIFIED, valid=repair_mask)
        result = self.decide(checked, repair=self.repair(repaired))
        self.assertEqual(result.pair, self.original)
        self.assertEqual(result.repair_reason, "repair_does_not_extend_verified_support")
        extended = self.mask("extended-support.png", [1, 1, 1, 0, 0, 0])
        repaired = replace(repaired, inputs=replace(repaired.inputs, valid_mask=self.full))
        result = self.decide(checked, repair=self.repair(repaired, extended))
        self.assertEqual(result.pair, self.repaired)
        self.assertEqual(result.covered_pixels, 3)

    def test_identical_repair_cannot_relabel_zero_displacement(self):
        self.corrected.write_bytes(self.after.read_bytes())
        same = bind_pair(self.before, self.corrected, target=self.target)
        original = self.candidate(self.original, GeometryStatus.UNKNOWN)
        result = self.decide(original, repair=self.repair(self.candidate(same, GeometryStatus.VERIFIED)))
        self.assertEqual(result.repair_reason, "repair_unchanged_bytes")
        self.assertEqual(result.route, GeometryRoute.DIAGNOSIS)

    def test_changed_files_invalidate_evidence(self):
        check = self.candidate(self.original, GeometryStatus.VERIFIED)
        check.geometry.receipt.path.write_text("changed", encoding="utf-8")
        self.assertEqual(self.decide(check).reason, "geometry_receipt_invalid")
        Image.new("RGB", (8, 8)).save(self.after)
        self.assertEqual(self.decide(check).reason, "original_input_changed")

    def test_bad_or_empty_support_never_accepted(self):
        for mask, reason in (
            (self.mask("empty.png", [0] * 6), "no_supported_target_pixels"),
            (self.mask("nonbinary.png", [255] * 6), "support_mask_requires_0_or_1"),
            (self.mask("wrong-shape.png", [1] * 6, size=(2, 3)), "support_mask_grid_mismatch"),
        ):
            with self.subTest(mask=mask):
                checked = self.candidate(self.original, GeometryStatus.VERIFIED, valid=mask)
                self.assertEqual(self.decide(checked).reason, reason)
        self.mask("valid.png", [0] * 6)
        checked = self.candidate(self.original, GeometryStatus.VERIFIED)
        self.assertEqual(self.decide(checked).reason, "stale_support_mask")

    def test_transparent_ones_are_not_valid_support(self):
        transparent = self.root / "transparent.png"
        Image.new("L", (3, 2), color=1).save(transparent, transparency=1)
        checked = self.candidate(self.original, GeometryStatus.VERIFIED, valid=bind_file(transparent))
        self.assertEqual(self.decide(checked).reason, "support_mask_has_transparency")

    def test_target_must_fit_comparable_image_bounds(self):
        with self.assertRaisesRegex(ValueError, "outside the T1 grid"):
            bind_pair(self.before, self.after, target=(7, 7, 2, 2))
        smaller = self.picture("small.png", 10, size=(2, 2))
        pair = bind_pair(self.before, smaller, target=self.target)
        checked = self.candidate(pair, GeometryStatus.VERIFIED)
        self.assertEqual(adjudicate_geometry(pair, None, checked).reason, "target_outside_comparable_after_grid")
