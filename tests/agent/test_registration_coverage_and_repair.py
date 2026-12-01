"""Exercise the fixed building workflow with evidence-conditioned input repair."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from agent_framework.building_review import BuildingReview, task_contract
from agent_framework.review_handoff import digest, finalize, observed_coverage


class CoverageAndRepairTests(unittest.TestCase):
    conditional = "若工具证据支持修复，请修复后再检测"
    tile = dict(width=256,height=256,bands=3)

    def start(self,question,folder=Path(".")):
        llm=Mock()
        llm.chat.return_value=json.dumps(dict(mask_policy="retain",repair="inspect",size=16))
        tools={"detect_building_change","review_candidates","stats_report"}
        contract,pair=task_contract(llm,question,json.dumps(dict(image_before="A",image_after="B")),tools,required=True)
        flow=BuildingReview(contract,pair,folder)
        flow.observe(dict(same_grid_metadata=True,before=self.tile,after=self.tile))
        return flow

    def test_conditional_input_repair_quotes_both_clauses_and_rechecks(self):
        flow=self.start("请检测建筑变化。"+self.conditional+"；若发现伪变化，请标记。")
        self.assertEqual(flow.contract["repair_quote"],self.conditional)
        self.assertFalse(flow.contract["view_correction"])
        flow.observe(dict(heuristic_flags=["after.low_mean_brightness"]))
        self.assertEqual(flow.next,("repair_match",dict(reference="A",source="B")))
        flow.observe(dict(image="corrected"))
        self.assertEqual(flow.next,("quality_inspect",dict(before="A",after="corrected")))

    def test_missing_evidence_prohibition_and_wrong_target_do_not_repair(self):
        for question,flags in (
            (self.conditional+"。我猜T2曝光异常。",["pair.after_has_lower_gradient_metrics"]),
            (self.conditional+"。不要修复。",["after.low_mean_brightness"]),
            (self.conditional+"。不能修改输入，也不要改掩膜。",["after.low_mean_brightness"]),
            (self.conditional+"。撤回修复授权。",["after.high_mean_brightness"]),
            ("仅当我再次书面确认后才允许修复曝光。",["after.low_mean_brightness"]),
            ("允许修复曝光，但必须先经客户书面签批。",["after.low_mean_brightness"]),
            ("曝光修复须先取得人工批准，再执行亮度匹配。",["after.low_mean_brightness"]),
            ("等待我方再次确认，请匹配亮度。",["after.low_mean_brightness"]),
            ("若我批准，请修复曝光。",["after.low_mean_brightness"]),
            ("请修复曝光，修复前须经本人同意。",["after.low_mean_brightness"]),
            (self.conditional+"。修复前先向我确认。",["after.high_mean_brightness"]),
            (self.conditional+"；需书面批准后才可匹配亮度。",["after.high_mean_brightness"]),
            ("若工具证据支持修复，请修复掩膜。",["after.low_mean_brightness"]),
            ("如果可能有曝光问题，是否可以校正亮度？",["after.high_mean_brightness"]),
            (self.conditional,["after.low_mean_brightness","before.low_texture_or_constant"])):
            with self.subTest(question=question):
                flow=self.start(question)
                flow.observe(dict(heuristic_flags=flags))
                self.assertIsNone(flow.next)
                self.assertNotIn("exposure_repair",flow.facts)
        flow=self.start(self.conditional)
        flow.observe(dict(heuristic_flags=[]))
        self.assertEqual(flow.next[0],"alignment_inspect")
        flow.observe(dict(status="unknown"))
        self.assertIsNone(flow.next)
        self.assertNotIn("exposure_repair",flow.facts)

    def test_explicit_input_repair_with_separate_mask_approval(self):
        flow=self.start("掩膜调整须经客户同意。请匹配亮度。")
        flow.observe(dict(heuristic_flags=["after.low_mean_brightness"]))
        self.assertEqual(flow.next,("repair_match",dict(reference="A",source="B")))
        self.assertFalse(flow.contract["view_correction"])

    def test_partial_registration_is_bound_to_bytes_at_tool_return(self):
        for mutation in ("intact","changed","deleted","absent_at_receipt"):
            with self.subTest(mutation=mutation), TemporaryDirectory() as temp:
                root=Path(temp)
                valid=root/"registration.png"
                if mutation!="absent_at_receipt":
                    valid.write_bytes(b"observed validity")
                flow=self.start("建筑复核",root)
                flow.observe(dict(heuristic_flags=[]))
                flow.observe(dict(status="misaligned"))
                self.assertEqual(flow.next[0],"alignment_register")
                flow.observe(dict(status="registered",valid_mask=str(valid),
                                  coverage=dict(fully_valid=False,valid_pixels=64000,total_pixels=65536)))
                self.assertIsNone(flow.next)
                if mutation!="absent_at_receipt":
                    self.assertEqual(flow.facts["registration"]["valid_mask_sha256"],digest(valid))
                if mutation=="changed":
                    valid.write_bytes(b"replacement")
                if mutation=="deleted":
                    valid.unlink()
                note=finalize(flow,[],root/"turn.json")
                path=Path(flow.facts["manual_handoff"])
                coverage=json.loads(path.read_text(encoding="utf8"))["coverage"]
                if mutation=="intact":
                    self.assertEqual(coverage["valid_pixels"],64000)
                    self.assertEqual(digest(path.parent/coverage["mask"]["path"]),digest(valid))
                else:
                    self.assertIsNone(coverage["mask"])
                    self.assertIsNone(coverage["valid_pixels"])
                    self.assertFalse((path.parent/"valid.png").exists())
                    self.assertIn("重新配准",note)
                    with self.assertRaisesRegex(ValueError,"重新配准"):
                        observed_coverage(flow.facts,[],path.parent,require_verified=True)
