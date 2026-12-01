"""Regression tests for the single-tile review contract and its file handoff."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agent_framework.building_review import BuildingReview, task_contract
from algorithms.change_review.decision import checked_decision, record_decision


class BuildingContractTests(unittest.TestCase):
    pair = {"image_before": "A.png", "image_after": "B.png"}
    tools = {"detect_building_change", "review_candidates", "stats_report", "grid_inspect", "quality_inspect",
             "alignment_inspect", "alignment_inspect_with_local_motion"}
    local = dict(method="reciprocal_local_motion_v1", status="no_verified_displacement")

    def test_grid_quotes_and_negative_authorization(self):
        from agent_framework import grid_review
        grid = dict(supported=True, tile="按256像素切块", inspect="逐块检查质量与对齐",
                    detect="通过才做建筑变化检测", restore="按原位置拼接")
        question = "，".join(grid[key] for key in ("tile", "inspect", "detect", "restore"))
        self.assertTrue(grid_review.supported(question, {"grid": grid}))
        self.assertFalse(grid_review.supported(question + "，不要检测。", {"grid": grid}))
        self.assertFalse(grid_review.supported(question, {"grid": dict(grid, restore="未出现的授权")}))

    def test_manual_preparation_ends_after_input_checks(self):
        for text in ("仅人工判读，请检查质量。", "请检查输入。我没有授权自动检测。", "只检查建筑影像质量，然后交给人工，别运行检测。",
                     "两个时相都留给判读员，变化分析先别跑。"):
            flow = BuildingReview(self.parse(text), self.pair, Path("."))
            self.assertEqual(flow.next[0], "grid_inspect")
            flow.observe({})
            self.assertEqual(flow.next[0], "quality_inspect")
            flow.observe({"heuristic_flags": []})
            self.assertIsNone(flow.next)
            self.assertEqual(flow.outcome, "needs_review")
        self.assertFalse(self.parse("请复核建筑变化，检查失败才转人工。")["manual_only"])

    def test_confirmed_pixel_area_and_unscaled_request(self):
        contract = self.parse("确认像元是 0.5 米乘 0.5 米，请统计平方米。")
        self.assertTrue(contract["area_requested"])
        self.assertEqual(contract["provided_area"], 0.25)
        self.assertNotIn("provided_area", self.parse("未确认像元是 0.5 米乘 0.5 米。"))
        for text in ("不能确认像元为2米乘3米。", "像元是2米乘3米吗？", "像元是2米乘3米。这个尺度有误。"):
            self.assertNotIn("provided_area", self.parse(text))
        self.assertEqual(self.parse("像元是2米乘3米。更正，实际像元是1米乘2米。")["provided_area"], 2)
        self.assertEqual(self.parse("已确认像元东西向和南北向都是半米。")["provided_area"], 0.25)
        self.assertNotIn("provided_area", self.parse("像元是2米乘3米，但我不确定，请不要用这个尺寸换算。"))
        self.assertEqual(self.parse("像元是2米乘3米，没有其他疑问。")["provided_area"], 6)
        with self.assertRaisesRegex(ValueError, "一致"):
            self.parse("像元是2米乘3米，像元是5米乘6米。")

    def test_compare_preserves_requested_order_and_explicit_absences(self):
        contract = self.parse("BIT 和 TinyCD 的预测各跑一遍，把两个面积占比并列给我。")
        self.assertEqual(contract["compare"], ["bit", "tinycd"])
        self.assertEqual(contract["available_backends"], ["tinycd"])
        exclusive = self.parse("不要分别用 TinyCD 和 BIT 检测建筑变化，只用 TinyCD。")
        self.assertEqual(exclusive["backend"], "tinycd")
        self.assertFalse(exclusive["compare"])
        only = self.parse("只准用 TinyCD，不要拿 BIT 来比较建筑变化。")
        self.assertEqual(only["backend"], "tinycd")
        self.assertFalse(only["compare"])
        reject_switch = self.parse("建筑变化只准用 TinyCD。不要擅自改用 BIT。")
        self.assertEqual(reject_switch["backend"], "tinycd")
        with self.assertRaisesRegex(ValueError, "bit_detect_building_change"):
            self.parse("建筑变化只准用 TinyCD。现在改用 BIT。")
        with self.assertRaisesRegex(ValueError, "明确指定"):
            self.parse("不要运行 TinyCD 和 BIT 检测建筑变化。")

    def test_second_unreadable_prediction_keeps_the_measured_first_row(self):
        import numpy as np
        import rasterio
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "first.png"
            with rasterio.open(path, "w", driver="PNG", width=256, height=256,
                               count=1, dtype="uint8") as ds:
                ds.write(np.ones((256, 256), dtype="uint8"), 1)
            contract = self.parse("TinyCD 和 BIT 分别运行，比较建筑变化。")
            contract["available_backends"] = ["tinycd", "bit"]
            flow = BuildingReview(contract, dict(before="a", after="b"), Path(temp))
            meta = dict(width=256, height=256, bands=3)
            flow.observe(dict(same_grid_metadata=True, before=meta, after=meta))
            flow.observe(dict(heuristic_flags=[]))
            flow.observe(dict(status="aligned", local_motion_check=self.local))
            flow.observe(dict(mask_path=str(path)))
            self.assertEqual(flow.next[0], "stats_measure")
            flow.observe(dict(building=dict(status="ok", mask=str(path), pixels=dict(changed=65536, valid=65536, share=1))))
            flow.observe(dict(mask_path=str(Path(temp)/"missing.png")))
            self.assertEqual(flow.outcome, "needs_review")
            self.assertEqual(flow.facts["comparison"]["tinycd"]["changed"], 65536)
            self.assertIn("missing", flow.facts["comparison"]["bit"])

    def test_partial_valid_geotiff_stops_before_detection(self):
        import numpy as np
        import rasterio
        from rasterio.transform import from_origin

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "partial.tif"
            bands = np.ones((3, 256, 256), dtype="uint8")
            bands[1, 0, 0] = 0
            with rasterio.open(path, "w", driver="GTiff", width=256, height=256,
                               count=3, dtype="uint8", nodata=0, crs="EPSG:32650",
                               transform=from_origin(500000, 3000000, 2, 3)) as ds:
                ds.write(bands)
            flow = BuildingReview(self.parse("建筑变化平方米"), dict(before=str(path), after=str(path)), Path(temp))
            tile = dict(width=256, height=256, bands=3, nodata=[0]*3)
            flow.observe(dict(before=tile, after=tile, same_grid_metadata=True))
            self.assertIsNone(flow.next)
            self.assertEqual(flow.facts["common_valid_pixels"], 65535)
            self.assertEqual(flow.facts["inferred_pixels"], 0)

    def parse(self, question, alignment="", **overrides):
        contract = dict(mask_policy="retain", repair="inspect", size=16, policy_quote="", alignment_quote=alignment)
        llm = Mock()
        llm.chat.return_value = json.dumps({**contract, **overrides})
        return task_contract(llm, question, json.dumps(self.pair), self.tools, required=True)[0]

    def test_independent_alignment_must_be_an_affirmation_for_this_pair(self):
        for text in ("数据方尚未确认已对齐。", "如果已对齐就继续。", "本图是否已对齐？"):
            with self.subTest(text=text):
                self.assertEqual(self.parse(text, "已对齐")["alignment_quote"], "")
        text = "数据方独立确认已对齐。"
        self.assertEqual(self.parse(text, text)["alignment_quote"], text)

    def test_no_alignment_from_invented_quote(self):
        with self.assertRaises(ValueError):
            self.parse("请先检查。", "确认已对齐")

    def test_explicit_detector_is_required_and_cannot_silently_fall_back(self):
        for text in ("请用 BIT 复核建筑变化，不要去除小斑块", "不用 TinyCD，改用 BIT 复核建筑变化"):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "bit_detect_building_change"):
                task_contract(Mock(), text, json.dumps(self.pair), self.tools)
        with self.assertRaisesRegex(ValueError, "明确指定"):
            task_contract(Mock(), "不要用 BIT 复核建筑变化", json.dumps(self.pair), self.tools)
        with self.assertRaisesRegex(ValueError, "bit_detect_building_change"):
            task_contract(Mock(), "请使用 BIT 复核建筑变化", json.dumps(self.pair), self.tools)
        with self.assertRaisesRegex(ValueError, "不一致"):
            task_contract(Mock(), "请使用 TinyCD 复核建筑变化", json.dumps(self.pair), self.tools, backend="bit")

    def test_candidate_policy_must_quote_the_threshold_and_authorization(self):
        for text, quote in (("排除小斑块。", "排除小斑块"), ("不要排除小于16像素的斑块。", "排除小于16像素的斑块")):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.parse(text, mask_policy="adopt", policy_quote=quote)

    def test_required_flow_fails_closed_after_two_invalid_replies(self):
        llm = Mock()
        llm.chat.return_value = "null"
        with self.assertRaises(ValueError):
            task_contract(llm, "运行建筑复核", json.dumps(self.pair), self.tools, required=True)
        self.assertEqual(llm.chat.call_count, 2)
        self.assertIsNone(task_contract(llm, "统计森林面积", json.dumps(self.pair), self.tools))

    def test_gradient_warning_alone_does_not_authorize_exposure_repair(self):
        contract = self.parse("检测建筑变化。没有曝光异常。", repair="match")
        flow = BuildingReview(contract, dict(before="a", after="b"), Path("."))
        tile = dict(width=256, height=256, bands=3)
        flow.observe(dict(same_grid_metadata=True, before=tile, after=tile))
        self.assertEqual(flow.next[0], "quality_inspect")
        flow.observe(dict(heuristic_flags=["pair.after_has_lower_gradient_metrics"]))
        self.assertIsNone(flow.next)
        self.assertEqual(flow.outcome, "needs_review")
        self.assertIn("pair.after_has_lower_gradient_metrics", flow.summary)

    def test_large_pair_handoff_identifies_input_sizes_and_tile_requirement(self):
        flow = BuildingReview(self.parse("建筑复核"), dict(before="a", after="b"), Path("."))
        native = dict(width=1024, height=1024, bands=3)
        flow.observe(dict(same_grid_metadata=True, before=native, after=native))
        self.assertIsNone(flow.next)
        self.assertIn("1024×1024", flow.summary)
        self.assertIn("256×256", flow.summary)

    def test_missing_review_service_cannot_fall_back_to_unreviewed_delivery(self):
        llm = Mock()
        with self.assertRaisesRegex(ValueError, "review_candidates"):
            task_contract(llm, "单块 TinyCD 建筑变化复核报告", json.dumps(self.pair), self.tools - {"review_candidates"})
        llm.chat.assert_not_called()

    def test_discovered_geometry_route_requires_observed_local_evidence(self):
        combined = "alignment_inspect_with_local_motion"
        llm = Mock()
        llm.chat.return_value = json.dumps(dict(repair="inspect", mask_policy="retain"))
        for tools, name, local, outcome in (
            (self.tools, combined, self.local, "detect_building_change"),
            (self.tools, combined, dict(self.local, status="conflict"), None),
            (self.tools, combined, {}, None),
            (self.tools - {combined}, "alignment_inspect", {}, None),
        ):
            with self.subTest(name=name, local=local):
                contract, pair = task_contract(llm, "建筑复核", json.dumps(self.pair), tools, required=True)
                flow = BuildingReview(contract, pair, Path("."))
                tile = dict(width=256, height=256, bands=3)
                flow.observe(dict(same_grid_metadata=True, before=tile, after=tile))
                flow.observe(dict(heuristic_flags=[]))
                self.assertEqual(flow.next, (name, pair))
                flow.observe(dict(status="aligned", local_motion_check=local))
                self.assertEqual(flow.next[0] if flow.next else None, outcome)
                if not outcome:
                    self.assertEqual(flow.outcome, "needs_review")

    def test_registration_result_and_recheck_control_detector_input(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        valid = Path(tmp.name)/"valid.png"
        valid.write_bytes(b"registered coverage")
        for status, fully_valid, recheck, proceeds in (
            ("refused", False, None, False),
            ("registered", True, "unknown", False),
            ("noop", True, "aligned", True),
        ):
            with self.subTest(status=status, recheck=recheck):
                flow = BuildingReview(self.parse("建筑复核"), dict(before="a", after="b"), Path("."))
                tile = dict(width=256, height=256, bands=3)
                flow.observe(dict(same_grid_metadata=True, before=tile, after=tile))
                flow.observe(dict(heuristic_flags=[]))
                flow.observe(dict(status="misaligned"))
                self.assertEqual(flow.next[0], "alignment_register")
                flow.observe(dict(status=status, coverage=dict(fully_valid=fully_valid),
                                  valid_mask=str(valid), aligned_image="registered"))
                if recheck:
                    self.assertEqual(flow.next, ("alignment_inspect_with_local_motion", dict(before="a", after="registered")))
                    flow.observe(dict(status=recheck, local_motion_check=self.local))
                if proceeds:
                    self.assertEqual(flow.next, ("detect_building_change", dict(image_before="a", image_after="registered")))
                else:
                    self.assertIsNone(flow.next)

    def test_requested_flip_runs_even_without_specks(self):
        text = "请对整个图块执行同模型翻转补证。"
        contract = self.parse(text, mask_policy="supplement", policy_quote=text)
        flow = BuildingReview(contract, dict(before="a", after="b"), Path("."))
        tile = dict(width=256, height=256, bands=3)
        flow.observe(dict(same_grid_metadata=True, before=tile, after=tile))
        flow.observe(dict(heuristic_flags=[]))
        flow.observe(dict(status="aligned", local_motion_check=self.local))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        initial = Path(tmp.name) / "initial.png"
        initial.write_bytes(b"fixture mask")
        flow.observe(dict(mask_path=str(initial)))
        self.assertEqual(flow.next[0], "review_candidates")
        flow.observe(dict(candidates=dict(remove_specks=dict(removed=0)), decision="review"))
        self.assertEqual(flow.next[0], "review_flip_evidence")
        flow.observe(dict(probability="prob.npy",peer="flipped.png"))
        self.assertEqual(flow.next[0], "review_candidates")
        self.assertEqual(flow.next[1]["disposition"], "pending")
        flow.observe(dict(candidates={},decision="pending_review"))
        tool, args = flow.next
        self.assertEqual(tool, "stats_report")
        self.assertEqual(args["request"]["inputs"]["building"]["mask"], str(initial))


class DecisionHandoffTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.mask, self.candidate, self.valid = [self.root / n for n in ("initial", "candidate", "valid")]
        for path in (self.mask, self.candidate, self.valid):
            path.write_bytes(path.name.encode())

    def record(self, mask, disposition, **opts):
        folder = self.root / disposition
        folder.mkdir(exist_ok=True)
        request = dict(mask=dict(path=str(mask), foreground=1), valid=dict(path=str(self.valid), foreground=1))
        report = dict(request=request, candidates={"remove_specks": dict(mask=str(self.candidate))},
                      regions=[], valid_pixels=16)
        return Path(record_decision(folder, report, disposition, "test fixture", **opts))

    def test_candidate_and_coverage_must_match_the_parent_review(self):
        parent = self.record(self.mask, "retain")
        with self.assertRaisesRegex(ValueError, "not a candidate"):
            self.record(self.mask, "adopt", parent=parent)
        adopted = self.record(self.candidate, "adopt", parent=parent)
        source = dict(mask=str(self.candidate), valid_mask=str(self.valid))
        self.assertEqual(Path(checked_decision(adopted, source, self.root)["initial"]["path"]), self.mask)
        self.valid.write_bytes(b"changed coverage")
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.record(self.candidate, "adopt", parent=parent)
        with self.assertRaisesRegex(ValueError, "coverage"):
            checked_decision(adopted, source, self.root)

    def test_statistics_rejects_unreviewed_or_replaced_artifacts(self):
        decision = self.record(self.mask, "retain")
        with self.assertRaisesRegex(ValueError, "coverage"):
            checked_decision(decision, dict(mask=str(self.mask), fully_valid=True), self.root)
        self.mask.write_bytes(b"changed mask at same path")
        with self.assertRaisesRegex(ValueError, "reviewed version"):
            checked_decision(decision, dict(mask=str(self.mask), valid_mask=str(self.valid)), self.root)
