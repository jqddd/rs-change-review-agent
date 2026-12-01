"""An unresolved alignment needs evidence tied to both of the current inputs."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agent_framework.evidence_gates import gradient_evidence, resolve_alignment
from agent_framework.building_review import BuildingReview, task_contract


def quality_example(blurred=False):
    def report(gain, blur):
        cells = [dict(bbox=[x, y, x + 64, y + 64], heuristic_flags=[], texture_assessment="measurable",
                      brightness={"variance": 1000 * gain ** 2},
                      sharpness={"laplacian_variance": 200 * gain ** 2 * blur,
                                 "tenengrad_energy": 900 * gain ** 2 * blur})
                 for y in range(0, 256, 64) for x in range(0, 256, 64)]
        return dict(heuristic_flags=[], texture_assessment="measurable", validation=dict(valid=True), tiles=cells)
    return dict(heuristic_flags=["pair.after_has_lower_gradient_metrics"], config_version="test",
                images=dict(before=report(1, 1), after=report(.5, .1 if blurred else 1)))


class GateTests(unittest.TestCase):
    def test_exposure_repair_requires_permission_and_a_usable_reference(self):
        model = Mock()
        model.chat.return_value = json.dumps(dict(mask_policy="retain", repair="match", size=16))
        paths = dict(image_before="A.png", image_after="B.png")
        tools = {"detect_building_change","review_candidates","stats_report"}
        tile = dict(width=256,height=256,bands=3)
        for question, flags, permits in [
            ("T2曝光异常，请匹配亮度。", ["after.low_mean_brightness"], True),
            ("请检查曝光。", ["after.low_mean_brightness"], False),
            ("请只做几何校正。", ["after.low_mean_brightness"], False),
            ("请匹配亮度。不要修复。", ["after.low_mean_brightness"], False),
            ("请匹配亮度。", ["after.low_mean_brightness","before.low_texture_or_constant"], False),
        ]:
            with self.subTest(question=question):
                contract, pair = task_contract(model, question, json.dumps(paths), tools, required=True)
                flow = BuildingReview(contract, pair, Path("."))
                flow.observe(dict(same_grid_metadata=True, before=tile, after=tile))
                flow.observe(dict(heuristic_flags=flags))
                if permits:
                    self.assertEqual(flow.next[0], "repair_match")
                    flow.observe(dict(image="derived.png"))
                    self.assertEqual(flow.next, ("quality_inspect", dict(before="A.png", after="derived.png")))
                    self.assertEqual(flow.facts["exposure_repair"]["authorization"], "请匹配亮度")
                else:
                    self.assertIsNone(flow.next)

    def test_normal_route_requires_alignment_after_corroborating_a_gradient_warning(self):
        tile = dict(width=256, height=256, bands=3)
        for status, proceeds in (("unknown", False), ("refused", False), ("aligned", True)):
            with self.subTest(status=status):
                contract = dict(repair="inspect", alignment_quote="已经对齐")
                flow = BuildingReview(contract, dict(before="A.png", after="B.png"), Path("."))
                flow.observe(dict(same_grid_metadata=True, before=tile, after=tile))
                flow.observe(quality_example())
                self.assertEqual(flow.next[0], "alignment_inspect")
                flow.observe(dict(status=status, reason="weak_or_ambiguous_phase_peak"))
                if proceeds:
                    self.assertEqual(flow.next[0], "detect_building_change")
                else:
                    self.assertEqual(flow.outcome, "needs_review")
                    self.assertIsNone(flow.next)

    def test_relative_gain_requires_each_epochs_measurable_texture(self):
        self.assertEqual(gradient_evidence(quality_example())["supporting_cells"], 16)
        self.assertIsNone(gradient_evidence(quality_example(blurred=True)))
        missing = quality_example()
        missing["images"]["after"].pop("tiles")
        self.assertIsNone(gradient_evidence(missing))
        mixed = quality_example()
        mixed["heuristic_flags"].append("after.low_mean_brightness")
        self.assertIsNone(gradient_evidence(mixed))

    def test_customer_statement_cannot_replace_a_measurement(self):
        for reason in ("", "insufficient_texture", "ambiguous_repeated_texture"):
            resolver = resolve_alignment({}, dict(status="unknown", reason=reason),
                                         dict(alignment_quote="已对齐", rigid_verifier_available=True))
            with self.assertRaises(StopIteration) as end:
                next(resolver)
            self.assertEqual(end.exception.value["status"], "unknown")

    def test_local_displacement_vetoes_global_identity_and_supplemental_matching(self):
        for status in ("aligned", "unknown"):
            result = dict(status=status, reason="weak_or_ambiguous_phase_peak",
                          local_motion_check={"status": "conflict"})
            resolver = resolve_alignment({}, result, dict(rigid_verifier_available=True))
            with self.assertRaises(StopIteration) as end:
                next(resolver)
            self.assertEqual(end.exception.value["status"], "unknown")
            self.assertEqual(end.exception.value["reason"], "conflicting_local_displacement")

    def test_correspondences_must_describe_current_files(self):
        with TemporaryDirectory() as tmp:
            pair = {k: str(Path(tmp) / k) for k in ("before", "after")}
            inputs = {}
            for k, path in pair.items():
                blob = k.encode()
                Path(path).write_bytes(blob)
                inputs[k] = dict(path=path, sha256=hashlib.sha256(blob).hexdigest())
            original = dict(status="unknown", reason="weak_or_ambiguous_phase_peak")
            contract = dict(rigid_verifier_available=True)
            support = dict(status="aligned", inputs=inputs, method="opencv_reciprocal_template_v1", reason="controls")
            for changed in (False, True):
                if changed:
                    Path(pair["after"]).write_bytes(b"replacement")
                resolver = resolve_alignment(pair, original, contract)
                self.assertEqual(next(resolver), ("alignment_verify_rigid", pair))
                with self.assertRaises(StopIteration) as end:
                    resolver.send(support)
                self.assertEqual(end.exception.value["status"], "unknown" if changed else "aligned")
