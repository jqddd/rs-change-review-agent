import ast
from pathlib import Path
import unittest

from scripts.scene_c_diagnosis import _MESSAGES, render_diagnosis


class SceneDiagnosisTest(unittest.TestCase):
    def test_covers_every_supported_v2_diagnosis_reason(self):
        root = Path(__file__).resolve().parents[2]
        source = root / "agent_framework/scene_session.py"
        tree = ast.parse(source.read_bytes())
        help_map = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                        and getattr(node.targets[0], "id", None) == "_HELP")
        expected = set(ast.literal_eval(help_map)) | {"diagnosis_requested"}
        # Historical jobs can still be opened from the workbench.
        expected |= {"geometry_unknown", "geometry_misaligned", "geometry_conflict", "geometry_mismatch"}
        self.assertEqual(set(_MESSAGES), expected)
        for reason in expected:
            with self.subTest(reason=reason):
                self.assertTrue(render_diagnosis([{"outcome": "diagnosis", "reason": reason}]))

    def test_first_diagnosis_is_used_without_treating_later_attempt_finished_as_a_reason(self):
        for reason, expected in (
            ("source_pair_mismatch", "不同母景"),
            ("not_temporal_pair", "并非真实的前后两期"),
            ("diagnosis_requested", "主动提前结束"),
            ("geometry_unknown", "几何对应关系尚未核实"),
            ("geometry_misaligned", "两期影像有错位"),
            ("geometry_conflict", "几何证据相互冲突"),
            ("grid_unverified", "坐标网格是否可比尚未核实"),
            ("source_registration_missing", "缺少来源登记"),
            ("source_conflict", "声明来源与已登记来源冲突"),
            ("incomplete_target_support", "未覆盖整个目标窗"),
            ("quality_unusable_or_unknown", "影像质量不足"),
            ("insufficient_texture", "纹理不足"),
            ("suspected_sharpness_loss", "可能不够清晰"),
            ("ambiguous_source_frames", "单帧原图"),
            ("ambiguous_source_orientation", "原图方向不明确"),
            ("unsupported_source_format", "影像格式无法处理"),
            ("no_same_domain_backend", "没有启用适用的检测模型"),
            ("no_unique_fixed_backend", "没有唯一可用的固定检测模型"),
        ):
            with self.subTest(reason=reason):
                text = render_diagnosis([
                    {"outcome": "incomplete", "reason": "inputs_inspected"},
                    {"outcome": "diagnosis", "reason": reason, "guidance": "PRIVATE"},
                    {"outcome": "diagnosis", "reason": "attempt_finished"},
                ])
                self.assertIn(expected, text)
                self.assertIn("本次未交付", text)
                self.assertIn("当前回执没有提供已核实的输入有效范围", text)
                self.assertTrue(text.endswith("本次未发布变化统计，不能据此认定没有变化。"))
                self.assertNotIn("首要原因：", text)
                self.assertNotIn("处理建议：", text)
                self.assertNotIn("PRIVATE", text)
                self.assertNotIn("已执行", text)

    def test_refuses_to_guess_after_invalid_or_non_diagnosis_first_terminal_reply(self):
        for first in (
            {"outcome": "technical_failure", "reason": "source_conflict"},
            {"outcome": "strict_full", "reason": "delivered"},
            {"outcome": "diagnosis"},
            {"outcome": "diagnosis", "reason": "attempt_finished"},
            {"outcome": "diagnosis", "reason": "unknown_hint"},
            {"outcome": "diagnosis", "reason": "geometry_unknown", "public_delivery": True},
            {"outcome": "diagnosis", "reason": "geometry_unknown", "public_delivery": None},
            {"outcome": "diagnosis", "reason": "geometry_unknown", "public_delivery": "false"},
            {"outcome": "diagnosis", "reason": "geometry_unknown", "public_delivery": 0},
            {"outcome": "incomplete", "public_delivery": True},
        ):
            with self.subTest(first=first):
                self.assertIsNone(render_diagnosis([first]))
                self.assertIsNone(render_diagnosis([first, {"outcome": "diagnosis", "reason": "geometry_unknown"}]))
        self.assertIsNone(render_diagnosis([{"outcome": "incomplete", "reason": "inputs_inspected"}]))

    def test_uses_only_checked_direct_mcp_scope_and_keeps_zero_distinct_from_unknown(self):
        response = {"outcome": "diagnosis", "reason": "no_supported_target_pixels",
                    "target_pixels": 65536, "input_valid_pixels": 0,
                    "report_covered_pixels": 0, "public_delivery": False,
                    "target": [123, 456, 4, 4], "valid_pixels": 99, "changed_pixels": 4,
                    "guidance": "PRIVATE", "path": "C:/PRIVATE", "next_action": "PRIVATE"}
        valid = render_diagnosis([response])
        self.assertIn("整个目标窗共 65,536 像素，已核实的输入有效范围为 0 像素", valid)
        self.assertIn("报告覆盖范围为 0 像素", valid)
        partial = render_diagnosis([{**response, "reason": "incomplete_target_support", "input_valid_pixels": 6}])
        self.assertIn("已核实的输入有效范围为 6 像素", partial)
        self.assertIn("请补充覆盖该目标窗的两期原图", partial)
        full = render_diagnosis([{**response, "reason": "geometry_unknown", "input_valid_pixels": 65536}])
        self.assertIn("已核实的输入有效范围为 65,536 像素", full)
        for number in (None, 0, 6, False, 65537, -1, "PRIVATE"):
            text = render_diagnosis([{**response, "reason": "explicit_support_unverified", "input_valid_pixels": number}])
            self.assertIn("整个目标窗共 65,536 像素，输入有效范围尚未核实", text)
            self.assertNotIn("PRIVATE", text)
            self.assertNotIn("123", text)
            self.assertNotIn("99", text)
        unchecked = render_diagnosis([{**response, "target_pixels": "PRIVATE", "report_covered_pixels": "PRIVATE"}])
        self.assertIn("当前回执没有提供已核实的输入有效范围", unchecked)
        self.assertNotIn("整个目标窗共", unchecked)
        self.assertNotIn("报告覆盖范围", unchecked)

    def test_rejects_contradictory_counts_instead_of_rendering_a_later_diagnosis(self):
        reply = {"outcome": "diagnosis", "public_delivery": False, "target_pixels": 16}
        for reason, valid, covered in (
            ("no_supported_target_pixels", 6, 0),
            ("incomplete_target_support", 0, 0),
            ("incomplete_target_support", 17, 0),
            ("geometry_unknown", 16, 1),
        ):
            with self.subTest(reason=reason, valid=valid, covered=covered):
                first = {**reply, "reason": reason, "input_valid_pixels": valid, "report_covered_pixels": covered}
                later = {"outcome": "diagnosis", "reason": "diagnosis_requested"}
                self.assertIsNone(render_diagnosis([first, later]))

    def test_full_input_and_partial_geometric_support_asks_for_alignment_evidence(self):
        text = render_diagnosis([{"outcome": "diagnosis", "reason": "incomplete_target_support",
                                  "target_pixels": 65536, "input_valid_pixels": 65536,
                                  "public_delivery": False, "report_covered_pixels": 0}])
        self.assertIn("输入像素完整，但已核实的支持范围未覆盖整个目标窗", text)
        self.assertIn("请核对目标区对齐证据", text)
        self.assertIn("已核实的输入有效范围为 65,536 像素", text)
        self.assertNotIn("请补充覆盖", text)

    def test_early_refusals_hide_input_counts_and_manual_stop_requires_prior_inspection(self):
        scope = {"outcome": "diagnosis", "public_delivery": False, "target_pixels": 16, "input_valid_pixels": 6}
        for reason in ("source_registration_missing", "source_registration_mismatch", "source_not_verified",
                       "unregistered_raster_sidecar", "ambiguous_source_frames", "target_out_of_bounds",
                       "requires_rgb8_source", "grid_metadata_disagree", "no_same_domain_backend", "diagnosis_requested"):
            with self.subTest(reason=reason):
                text = render_diagnosis([{**scope, "reason": reason}])
                self.assertIn("输入有效范围尚未核实", text)
                self.assertNotIn("为 6 像素", text)
        after_inspection = render_diagnosis([{"outcome": "incomplete", "reason": "inputs_inspected"},
                                             {**scope, "reason": "diagnosis_requested"}])
        self.assertIn("已核实的输入有效范围为 6 像素", after_inspection)
