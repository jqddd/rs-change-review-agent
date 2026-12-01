"""Regression coverage for fixed backends and MCP response formats."""
import json
import unittest
from unittest.mock import Mock

from agent_framework.building_backends import BACKENDS, allows_view_correction, prediction_path
from agent_framework.building_review import task_contract
from agent_framework.lagent_agent import ReviewProtocol


class FixedBackendTests(unittest.TestCase):
    def parse(self, question, backend=None):
        llm = Mock()
        llm.chat.return_value = json.dumps(dict(repair="inspect",mask_policy="retain",size=16))
        tools = {*BACKENDS.values(), "grid_inspect","quality_inspect","review_candidates","stats_report"}
        return task_contract(llm, question, json.dumps(dict(image_before="A",image_after="B")),tools,backend=backend)[0]

    def test_fixed_backend_survives_model_and_source_mentions(self):
        self.assertEqual(self.parse("两期影像来自法国 FOTBCD 数据集，请检测建筑变化。","fotbcd")["backend"],"fotbcd")
        self.assertEqual(self.parse("请检测并复核建筑变化。")["backend"],"tinycd")
        self.assertEqual(self.parse("只用 SChanger 检测建筑变化。")["backend"],"schanger")
        self.assertEqual(self.parse("只用 HybridSiam-CD 检测建筑变化。")["backend"],"fotbcd")
        self.assertEqual(self.parse("请检测建筑变化。","schanger_levirplus")["backend"],"schanger_levirplus")
        for name in ("SChanger LEVIR-CD+","SChanger LEVIR-CD Plus"):
            self.assertEqual(self.parse(f"只用 {name} 检测建筑变化。")["backend"],"schanger_levirplus")
        self.assertEqual(self.parse("请比较 DDPM-CD 和 ChangeFormer 的建筑变化预测。")["compare"],
                         ["ddpm_cd","changeformer"])
        with self.assertRaisesRegex(ValueError,"不一致"):
            self.parse("只用 SChanger 检测建筑变化。","fotbcd")

    def test_json_response_wrappers_and_routing(self):
        self.assertIsNone(prediction_path({"text":"bad output"}))
        self.assertEqual(prediction_path({"text":'{"mask_path":"x"}'}),"x")
        self.assertEqual(prediction_path({"result":{"mask_path":"x"}}),"x")
        executor=Mock()
        executor.review.next=("ddpm_cd_detect_building_change",{})
        reply='{"tool":"ddpm_cd_detect_building_change","arguments":{}}'
        self.assertEqual(ReviewProtocol().parse(reply,executor),("",executor.review.next[0],"{}"))
        reply='{"tool":"invented_tool","arguments":{}}'
        self.assertNotEqual(ReviewProtocol().parse(reply,executor)[1],executor.review.next[0])

    def test_same_model_corrective_authorization(self):
        for question in ("请用同一模型复核，如有误报，请修正初始掩膜。",
                         "请用同一模型复核，请对原始预测掩膜加以修正，保留初始掩膜供核对。"):
            self.assertTrue(self.parse(question,"fotbcd")["view_correction"])
        for question in ("请用同一模型复核，请对误报进行修改说明，保持掩膜不变。",
                         "请用同一模型复核，请对误报进行修改说明。",
                         "请用同一模型复核，请对掩膜进行修改记录。",
                         "请用同一模型复核，有证据可以修正误报；但掩膜保持原样。"):
            self.assertFalse(self.parse(question,"fotbcd")["view_correction"])
        self.assertTrue(allows_view_correction("同一模型复核，有证据时可以修正误报和漏报，保留初始掩膜供核对。"))
        self.assertTrue(allows_view_correction("使用同模型复验，请对掩膜进行修正。"))
        self.assertTrue(allows_view_correction("同权重多视图复核，有证据时可采用候选掩膜。"))
        for question in ("请用同一模型多视图复核建筑变化，保留初始掩膜，请修正报告中的错别字。",
                         "同一模型复核，请修正预测结果中的文字。",
                         "同一模型复核，请修正候选掩膜文件名。",
                         "同一模型复核，请修正误报和漏报的文字描述。",
                         "允许同模型复核并据此修正误报漏报，但以原始掩膜交付。"):
            self.assertFalse(allows_view_correction(question))
        for clause in ("不可以修正预测。","能否修正预测？","可以修正，但最终报告用初始掩膜。",
                       "人工确认后才可以修正。","只观察，不要改。","保留原掩膜。"):
            self.assertFalse(allows_view_correction("同一模型复核，"+clause))
