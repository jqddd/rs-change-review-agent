import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock

from PIL import Image

from agent_framework.scene_geometry import (
    Candidate, Correspondence, GeometryRoute, GeometryStatus, GridStatus, InputSupport,
    SourceEvidence, adjudicate_geometry, bind_file, bind_pair,
)
from agent_framework.scene_measurement import PHASE, RIGID, SERVICE, measure_geometry


class SceneMeasurementTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name).resolve()
        self.work = self.root / "work"
        self.work.mkdir()
        self.before, self.after = self.root / "before.png", self.root / "after.png"
        self.make_images(256)
        self.phase = {
            "status": "aligned", "reason": "within_noop_tolerance", "method": "phase",
            "local_motion_check": {"status": "no_verified_displacement"},
            "input_metadata": {f"image_{role}": {"path": str(path), "shape": [256, 256, 3]}
                               for role, path in (("before", self.before), ("after", self.after))},
        }
        self.rigid = {
            "status": "aligned", "reason": "distributed_identity_within_one_pixel",
            "method": "opencv_reciprocal_template_v1",
            "inputs": {key: {"path": str(bound.path), "sha256": bound.sha256}
                       for key, bound in (("before", self.pair.before), ("after", self.pair.after))},
            "anchors": [{"x": x, "y": y, "dx": 0.0, "dy": 0.0}
                        for x, y in ((32, 32), (96, 96), (160, 32), (224, 96), (32, 224), (224, 224))],
            "quadrants": 4, "inliers": 6, "hull_fraction": .45,
            "residuals": [0] * 6, "corner_displacements": [0] * 4,
            "local_motion_check": {"status": "no_verified_displacement"},
        }
        self.invoke = AsyncMock()

    def make_images(self, size):
        Image.new("RGB", (size, size), color=(1, 3, 5)).save(self.before)
        Image.new("RGB", (size, size), color=(2, 4, 6)).save(self.after)
        self.pair = bind_pair(self.before, self.after, target=(0, 0, size, size))

    @staticmethod
    def envelope(response):
        return {"isError": False, "structuredContent": response, "content": []}

    async def measure(self):
        self.invoke.side_effect = [self.envelope(self.phase), self.envelope(self.rigid)]
        return await measure_geometry(self.invoke, pair=self.pair, work=self.work)

    async def test_verifies_bound_rigid_business_result_and_preserves_raw_evidence(self):
        check = await self.measure()
        self.assertIs(check.status, GeometryStatus.VERIFIED)
        self.assertEqual(check.pair, self.pair)
        self.assertTrue(check.receipt.current())
        record = json.loads(check.receipt.path.read_text(encoding="utf-8"))
        self.assertEqual(record["calls"], [{"tool": PHASE, "response": self.envelope(self.phase)},
                                           {"tool": RIGID, "response": self.envelope(self.rigid)}])
        self.assertEqual(record["target"], [0, 0, 256, 256])
        self.assertEqual(record["sha256"]["after"], self.pair.after.sha256)
        self.assertEqual([c.args[:2] for c in self.invoke.await_args_list], [(SERVICE, PHASE), (SERVICE, RIGID)])
        self.assertEqual(self.invoke.await_args.args[2], {"before": str(self.before), "after": str(self.after)})

    async def test_phase_unknown_does_not_undo_separate_verified_target(self):
        self.phase.update(status="unknown", reason="weak_or_ambiguous_phase_peak")
        self.assertIs((await self.measure()).status, GeometryStatus.VERIFIED)

    async def test_phase_aligned_without_independent_landmarks_is_unknown(self):
        self.rigid.update(status="unknown", reason="fewer_than_six_reciprocal_landmarks", anchors=[])
        self.assertIs((await self.measure()).status, GeometryStatus.UNKNOWN)

    def combined_rigid_failure(self, *, inliers=7, residuals=None, quadrants=4, hull=.42):
        self.phase.update(status="unknown", reason="weak_or_ambiguous_phase_peak")
        self.rigid["anchors"].append({"x": 64, "y": 224, "dx": 4.0, "dy": 0.0})
        self.rigid.update(status="unknown", reason="inconsistent_or_localized_landmarks",
                          inliers=inliers, residuals=residuals if residuals is not None else [0] * 7,
                          quadrants=quadrants, hull_fraction=hull)

    async def test_combined_rigid_failure_cannot_bypass_estimate_gate(self):
        self.combined_rigid_failure(inliers=6, residuals=[0] * 6 + [4])
        checked = await self.measure()
        mask = self.root / "valid.png"
        Image.new("L", (256, 256), color=1).save(mask)
        source = SourceEvidence(self.pair, Correspondence.TRUSTED, bind_file(self.before))
        candidate = Candidate(InputSupport(self.pair, GridStatus.COMPARABLE, True, bind_file(mask)), checked)
        decision = adjudicate_geometry(self.pair, source, candidate, estimate_authorized=True,
                                       strict_measurement=False)
        self.assertIs(decision.route, GeometryRoute.DIAGNOSIS)
        self.assertIs(checked.status, GeometryStatus.CONFLICT)

    async def test_combined_rigid_failure_non_inlier_is_conflict_even_with_small_residuals(self):
        self.combined_rigid_failure(inliers=6)
        self.assertIs((await self.measure()).status, GeometryStatus.CONFLICT)

    async def test_combined_rigid_failure_excess_residual_is_conflict_even_with_all_inliers(self):
        self.combined_rigid_failure(residuals=[0] * 6 + [4])
        self.assertIs((await self.measure()).status, GeometryStatus.CONFLICT)

    async def test_combined_rigid_failure_purely_limited_spread_is_unknown(self):
        self.combined_rigid_failure(quadrants=3, hull=.22)
        self.rigid["anchors"][-2]["x"] = 96
        self.rigid["anchors"][-1]["dx"] = 0
        self.assertIs((await self.measure()).status, GeometryStatus.UNKNOWN)

    async def test_combined_rigid_failure_without_separable_fields_is_not_estimate_eligible(self):
        self.combined_rigid_failure(quadrants=3)
        del self.rigid["inliers"]
        checked = await self.measure()
        self.assertIs(checked.status, GeometryStatus.CONFLICT)
        receipt = json.loads(checked.receipt.path.read_text(encoding="utf-8"))
        self.assertEqual(receipt["reason"], "rigid_landmark_failure_unresolved")

    async def test_conflicting_local_evidence_vetoes_a_positive_rigid_result(self):
        self.phase["local_motion_check"]["status"] = "conflict"
        self.assertIs((await self.measure()).status, GeometryStatus.CONFLICT)

    async def test_disagreement_between_methods_is_not_discarded(self):
        self.rigid.update(status="misaligned", reason="distributed_displacement")
        self.assertIs((await self.measure()).status, GeometryStatus.CONFLICT)

    async def test_misalignment_survives_when_other_method_is_unknown(self):
        self.phase.update(status="unknown", reason="weak_or_ambiguous_phase_peak")
        self.rigid.update(status="misaligned", reason="distributed_displacement")
        self.assertIs((await self.measure()).status, GeometryStatus.MISALIGNED)

    async def test_bare_aligned_claim_without_valid_anchors_is_protocol_error(self):
        self.rigid["anchors"][0]["x"] = -1
        with self.assertRaisesRegex(ValueError, "independent target evidence"):
            await self.measure()
        self.assertFalse(list(self.work.iterdir()))

    async def test_duplicate_anchor_is_not_independent_support(self):
        self.rigid["anchors"][1] = self.rigid["anchors"][0]
        with self.assertRaisesRegex(ValueError, "independent target evidence"):
            await self.measure()

    async def test_receipt_on_different_or_reversed_inputs_is_rejected(self):
        self.rigid["inputs"]["after"] = self.rigid["inputs"]["before"]
        with self.assertRaisesRegex(ValueError, "input mismatch: after"):
            await self.measure()

    async def test_changed_image_during_call_is_rejected(self):
        async def rewritten_input(service, tool, arguments):
            Image.new("RGB", (256, 256)).save(self.after)
            return self.envelope(self.phase)

        with self.assertRaisesRegex(ValueError, "changed during"):
            await measure_geometry(rewritten_input, pair=self.pair, work=self.work)

    async def test_mcp_text_response_and_standard_result_wrapper(self):
        self.invoke.side_effect = [
            {"isError": False, "content": [{"type": "text", "text": json.dumps(self.phase)}]},
            self.envelope({"result": self.rigid}),
        ]
        check = await measure_geometry(self.invoke, pair=self.pair, work=self.work)
        self.assertIs(check.status, GeometryStatus.VERIFIED)

    async def test_call_errors_are_not_business_diagnostics(self):
        self.invoke.return_value = {"isError": True, "content": []}
        with self.assertRaisesRegex(RuntimeError, "MCP returned isError"):
            await measure_geometry(self.invoke, pair=self.pair, work=self.work)
        self.assertFalse(list(self.work.iterdir()))

    async def test_non_native_target_is_unknown_without_calling_the_tool(self):
        self.make_images(128)
        check = await self.measure()
        self.assertIs(check.status, GeometryStatus.UNKNOWN)
        self.invoke.assert_not_awaited()
        self.assertIn("legacy_geometry_requires_native_rgb256", check.receipt.path.read_text(encoding="utf-8"))

    async def test_nonempty_work_is_not_overwritten(self):
        old = self.work / "geometry.json"
        old.write_text("prior attempt", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "empty absolute private directory"):
            await self.measure()
        self.assertEqual(old.read_text(encoding="utf-8"), "prior attempt")
        self.invoke.assert_not_awaited()
