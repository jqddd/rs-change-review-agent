"""Regression tests for the LEVIR-only overlap step."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from agent_framework import native_grid_review, overlap_review
from agent_framework.building_review import BuildingReview, task_contract
from agent_framework.review_handoff import digest
from mcp_services import levir_overlap


class LevirOverlapTest(unittest.TestCase):
    def test_first_window_and_true_boundary_coverage(self):
        target = [0, 0, 256, 256]
        boxes = levir_overlap.boxes(target, [384, 384])
        self.assertEqual(boxes, [target, [128, 0, 384, 256], [0, 128, 256, 384], [128, 128, 384, 384]])
        predictions = [np.full((256, 256), i, dtype=np.uint8) for i in range(4)]
        stitched, owner = levir_overlap.compose(target, boxes, predictions)
        expected = np.zeros((256, 256), dtype=np.uint8)
        expected[:192, 192:] = 1
        expected[192:, :192] = 2
        expected[192:, 192:] = 3
        np.testing.assert_array_equal(owner, expected)
        np.testing.assert_array_equal(stitched, expected)

    def test_m6_lookup_is_optional_and_only_for_authorized_levir(self):
        tools = {"grid_inspect", "quality_inspect", "alignment_inspect_with_local_motion",
                 "review_candidates", "stats_report", "schanger_levirplus_detect_building_change",
                 "schanger_detect_building_change", levir_overlap.TOOL, native_grid_review.TOOL}
        cases = [("schanger_levirplus", True, True, False), ("schanger_levirplus", False, True, False),
                 ("schanger_levirplus", True, False, False), ("schanger", True, True, False),
                 ("schanger_levirplus", True, True, True)]
        for model, allowed, available, position in cases:
            with self.subTest(model=model, allowed=allowed, available=available, position=position):
                with tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary)
                    pair = {side: str(root/side) for side in ("before", "after")}
                    for side, path in pair.items():
                        Path(path).write_text(side, encoding="ascii")
                    llm = Mock()
                    llm.chat.return_value = '{"repair":"inspect","mask_policy":"retain"}'
                    question = f"请用 {model} 做单块建筑变化检测，使用同一模型复核，提供统计报告。"
                    question += "允许修正已核实的误报和漏报。" if allowed else "保持掩膜不变。"
                    context = json.dumps({f"image_{side}": path for side, path in pair.items()})
                    contract, _ = task_contract(llm, question, context,
                        tools if available else tools - {levir_overlap.TOOL}, required=True)
                    flow = BuildingReview(contract, pair, root)
                    meta = dict(width=256, height=256, bands=3)
                    flow.observe(dict(same_grid_metadata=True, before=meta, after=meta))
                    flow.observe(dict(heuristic_flags=[]))
                    flow.observe(dict(status="aligned", local_motion_check=dict(method="reciprocal_local_motion_v1",
                                      status="no_verified_displacement")))
                    original = root/"initial.png"
                    original.write_bytes(b"mask")
                    flow.observe(dict(mask_path=str(original)))
                    decision = root/"decision.json"
                    decision.write_text(json.dumps(dict(selected=dict(sha256=digest(original)))), encoding="utf8")
                    if position:
                        flow.facts["position_review"] = {"accepted": True}
                    flow.observe(dict(decision=str(decision), candidates={}))
                    if model == "schanger_levirplus" and allowed and available and not position:
                        self.assertEqual(flow.next, (native_grid_review.TOOL, pair))
                        flow.observe(dict(status="not_found", reason="no_registered_source"))
                        self.assertEqual(flow.facts["overlap_review"]["decision"], "retained_initial")
                    self.assertEqual(flow.next[0], "stats_report")
                    self.assertEqual(flow.next[1]["request"]["inputs"]["building"]["mask"], str(original))

    def test_failed_zero_offset_never_selects_candidate(self):
        with self.assertRaisesRegex(ValueError, "original_view_did_not_reproduce_m5"):
            overlap_review.audit(dict(window=[0, 0, 256, 256]), dict(before="A", after="B"),
                "initial.png", "sha", dict(status="not_applied", reason="original_view_did_not_reproduce_m5"))

    def test_second_m6_and_m7_follow_the_audited_candidate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original, candidate = root/"initial.png", root/"candidate.png"
            original.write_bytes(b"v0")
            candidate.write_bytes(b"candidate")
            flow = BuildingReview.__new__(BuildingReview)
            flow.facts = {"overlap_inputs": True}
            flow.contract = dict(mask_policy="retain", size=16, view_correction=True, levir_overlap_available=True)

            def reviewed(path):
                decision = root / f"{path.stem}.json"
                decision.write_text(json.dumps(dict(selected=dict(sha256=digest(path)))), encoding="utf8")
                return dict(decision=str(decision), candidates={})

            def overlap_result(review, pair, selected, aligned):
                yield levir_overlap.TOOL, {}
                review.facts["overlap_review"] = dict(candidate=dict(sha256=digest(candidate)))
                return str(candidate)

            with patch.object(overlap_review, "run", overlap_result):
                steps = flow.finish_prediction(str(original), "schanger_levirplus", {}, {}, None, "", {})
                self.assertEqual(next(steps)[0], "review_candidates")
                self.assertEqual(steps.send(reviewed(original))[0], levir_overlap.TOOL)
                action, args = steps.send({})
                self.assertEqual((action, args["mask"]["path"]), ("review_candidates", str(candidate)))
                action, args = steps.send(reviewed(candidate))
            self.assertEqual(action, "stats_report")
            self.assertEqual(args["request"]["inputs"]["building"]["mask"], str(candidate))
