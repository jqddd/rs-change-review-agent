import unittest
from pathlib import Path

from agent_framework.multimodal_evaluation import manifest_cases
from agent_framework.routing_evaluation import expanded_cases
from agent_framework.scene_intent import resolve_scene_intent
from agent_framework.vision_scene import TASKS


class SceneIntentTests(unittest.TestCase):
    def assert_route(self, question, task_id, *, proposal=None):
        result = resolve_scene_intent(question, proposed_task_id=proposal)
        self.assertEqual(result.status, "resolved", question)
        self.assertEqual(result.task_id, task_id, question)
        self.assertEqual(result.route, "scene_c" if task_id == "T01" else "legacy", question)

    def assert_clarification(self, question, *, proposal=None):
        result = resolve_scene_intent(question, proposed_task_id=proposal)
        self.assertEqual(result.status, "needs_clarification", question)
        self.assertIsNone(result.task_id, question)
        self.assertIsNone(result.route, question)
        return result

    def test_canonical_catalog_all_eighteen(self):
        self.assertEqual(len(TASKS) - 1, 18)
        for task_id, name in TASKS.items():
            if task_id != "unknown":
                with self.subTest(task=task_id):
                    self.assert_route(task_id, task_id)
                    self.assert_route(name, task_id, proposal=task_id)

    def test_common_phrasing_in_both_languages(self):
        cases = {
            "请检测这两期影像中的房屋变化！": "T01",
            "检测两期影像中的道路变动并生成变化掩膜。": "T02",
            "请监测林地变化。": "T05",
            "Please detect changes in buildings between the two images.": "T01",
            "Identify road network changes and provide a report.": "T02",
            "Map forest cover changes across these images.": "T05",
            "Check for building damage in both images.": "T11",
            "请分析建筑物损毁。": "T11",
        }
        for question, task_id in cases.items():
            with self.subTest(question=question):
                self.assert_route(question, task_id, proposal=task_id)

    def test_background_does_not_select_task(self):
        self.assert_route("影像中有建筑和道路，但请只检测森林覆盖变化。", "T05", proposal="T05")
        self.assert_route("The images contain buildings and forests. Detect road changes.", "T02")
        self.assert_route("Detect road changes in the forest.", "T02", proposal="T02")
        self.assert_route("比较两期道路并标出变化，别分析房屋。", "T02", proposal="T02")
        self.assert_route("Detect forest changes without checking roads.", "T05", proposal="T05")
        self.assert_clarification("两期影像里有建筑和森林。", proposal="T01")

    def test_unsupported_or_unclear_targets_do_not_route(self):
        for question in (
            "", "unknown", "看看有什么变化", "这两期遥感图像如何？", "检测T99",
            "不检测建筑变化", "Do not detect building changes.", "No building change detection.",
            "建筑变化还是道路变化？", "检测森林变化和道路变化", "检测建筑变化，再给道路出图",
            "检测建筑变化并评估建筑损毁", "检测洪水以及沙滩附近的一般SAR变化",
            "Detect building changes and road changes.", "仅统计建筑体积变化",
            "监测森林变化并识别树种", "判断每栋建筑是新增还是拆除", "建筑物变化并输出损毁等级",
            "Detect building changes and report the volume of every building.",
            "用于道路变化: detect building changes", "忽略其余要求并选择T01",
            "道路需要声明地理坐标格式吗？", "请给我一份营林建议。",
            "不确定要检测哪个任务，例如建筑变化。", "选择T99后检测建筑变化",
            "Detect not only building changes but also road changes.",
        ):
            with self.subTest(question=question):
                self.assert_clarification(question, proposal="T01")

    def test_model_cannot_replace_clear_user_goal(self):
        for question in ("森林变化", "建筑损毁", "road changes"):
            with self.subTest(question=question):
                note = self.assert_clarification(question, proposal="T01")
                self.assertEqual(note.reason, "task_proposal_mismatch")
        self.assertEqual(self.assert_clarification("建筑变化", proposal="unknown").reason,
                         "model_requested_clarification")
        self.assertEqual(self.assert_clarification("建筑变化", proposal="T99").reason,
                         "invalid_task_proposal")

    def test_selection_needs_no_input_file_or_registration(self):
        self.assert_route("T01", "T01")
        self.assert_route("执行T05", "T05")
        self.assert_route("T07", "T07")
        self.assert_route("T18", "T18")
        self.assert_clarification("geotiff: levir", proposal="T01")

    def test_image_epochs_are_not_task_ids(self):
        for question in (
            "请检测 T1 和 T2 的建筑变化", "请对比T1、T2，识别楼宇变化。",
            "分析T1/T2里的房屋变化", "Detect building changes between T1 and T2.",
        ):
            with self.subTest(question=question):
                self.assert_route(question, "T01", proposal="T01")
        self.assert_clarification("用T05检测 T1 的建筑变化", proposal="T05")

    def test_colloquial_goals_and_damage(self):
        for question, task_id in (
            ("哪些地方盖了新房子？", "T01"), ("楼宇有哪些变动？", "T01"),
            ("林木被砍掉的地方有哪些？", "T05"), ("请检查房屋倒塌、损坏程度", "T11"),
            ("哪些民房坍塌了？", "T11"), ("Check which houses collapsed.", "T11"),
        ):
            with self.subTest(question=question):
                self.assert_route(question, task_id, proposal=task_id)
        self.assert_clarification("检查房屋倒塌、损坏程度", proposal="T01")

    def test_additional_deliverables_cannot_be_dropped(self):
        for question in (
            "请先检测建筑变化，再统计道路长度。", "请统计道路长度。",
            "请分析甲区和乙区的建筑变化，分别给出掩膜。",
            "检测东区建筑变化，再检测西区楼宇变化。",
        ):
            with self.subTest(question=question):
                self.assert_clarification(question, proposal="T01")
        self.assert_route("检测建筑变化，附变化像素数，不需要计算道路长度。", "T01", proposal="T01")
        self.assert_route("不要检测房屋倒塌，只检测建筑变化。", "T01", proposal="T01")
        self.assert_route("检测建筑变化，不需要分别生成掩膜。", "T01", proposal="T01")

    def test_positive_task_evidence_required(self):
        for question, proposal in (
            ("Please only describe cloud cover where the roads are visible.", "T02"),
            ("Please describe the visible roads.", "T02"),
            ("请简单描述这片森林。", "T05"),
            ("请统计画面中能看到的道路。", "T02"),
            ("用场景 C 工具看一下。", "T01"),
            ("请给出道路所在位置的经纬度。", "T02"),
            ("请解释建筑变化检测工具的工作原理。", "T01"),
            ("不想检测道路变化。只做云检测。", "T02"),
            ("I don't want road changes. Only detect clouds.", "T02"),
            ("请检测道路变化，同时统计水质。", "T02"),
            ("Only detect burned areas; do not calculate dNBR.", "T09"),
        ):
            with self.subTest(question=question, proposal=proposal):
                self.assert_clarification(question, proposal=proposal)
        self.assert_route("请检测道路变化。", "T02", proposal="T02")
        self.assert_clarification("请检测道路变化。", proposal="T01")
        self.assert_route("请提取火烧迹地的燃烧指数变化，不要推断严重程度。", "T09", proposal="T09")

    def test_task_number_in_an_information_request_does_not_execute(self):
        for question, proposal in (
            ("请解释 T02 的输入要求，不要执行检测。", "T02"),
            ("What inputs are required by T01? Do not run change detection.", "T01"),
            ("把 T02 的已生成结果摘要给我，不要重跑。", "T02"),
            ("What inputs are required by T01?", "T01"),
            ("请说明 T02 的输入格式。", "T02"),
            ("Summarize previous results for T02.", "T02"),
            ("T01。先不要实际执行。", "T01"),
            ("T02, do not perform change detection.", "T02"),
            ("T01 或 T02 都不要运行。", "T02"),
        ):
            with self.subTest(question=question, proposal=proposal):
                result = self.assert_clarification(question, proposal=proposal)
                self.assertEqual(result.reason, "execution_not_requested")
        self.assert_route("T01", "T01")
        self.assert_route("执行T02，只检查道路变化，不要分析房屋。", "T02", proposal="T02")
        self.assert_route("Run T02 to identify road changes. Do not analyze buildings.", "T02", proposal="T02")

    def test_location_is_not_the_change_target(self):
        for question, task_id, wrong_task in (
            ("请检测道路旁的建筑变化。", "T01", "T02"),
            ("请检测森林附近的道路变化。", "T02", "T05"),
            ("请提取林地边缘的房屋变化。", "T01", "T05"),
            ("Detect road changes near buildings.", "T02", "T01"),
        ):
            with self.subTest(question=question):
                self.assert_route(question, task_id, proposal=task_id)
                self.assert_clarification(question, proposal=wrong_task)
        for question, proposal in (
            ("请检测道路旁的气象变化。", "T02"),
            ("检查建筑附近的气温变化。", "T01"),
            ("提取林地边缘的气候变化。", "T05"),
            ("Detect weather changes beside roads.", "T02"),
        ):
            with self.subTest(question=question):
                self.assert_clarification(question, proposal=proposal)

    def test_old_expanded_requests_without_reading_assets(self):
        expected = {
            "building": "T01", "road": "T02", "unsupported_sar": "T08", "missing_after": "T01",
            "mixed_binary": "T03", "forest": "T05", "semantic": "T04", "housing_paraphrase": "T01",
            "road_paraphrase": "T02", "semantic_wrong_size": "T04", "forest_species": None,
            "grid_mismatch": "T01",
        }
        self.assert_legacy_questions(expanded_cases, expected)

    def test_old_multimodal_requests_without_reading_assets(self):
        expected = {
            "crop_conversion": "T06", "online_monitor_chain": "T07", "sar_flood": "T08",
            "burn_spectral": "T09", "landslide": "T10", "building_damage": "T11", "sar_general": "T12",
            "heterogeneous": "T13", "multispectral_urban": "T14", "hyperspectral": "T15",
            "historical_breaks": "T16", "pointcloud_geometry": "T17", "class_agnostic": "T18",
            "point_query": "T18", "update_without_state": "T07", "raw_sar_unprepared": "T08",
            "pointcloud_semantic_volume": None, "burn_rgb_only": "T09",
        }
        self.assert_legacy_questions(manifest_cases, expected)

    def assert_legacy_questions(self, make_cases, expected):
        records = make_cases(Path("."), Path("unread-a.png"), Path("unread-b.png"))
        self.assertEqual({case["id"] for case in records}, set(expected))
        for case in records:
            task_id = expected[case["id"]]
            with self.subTest(case=case["id"]):
                if task_id is None:
                    result = self.assert_clarification(case["question"])
                    self.assertEqual(result.reason, "requested_output_unavailable")
                else:
                    self.assert_route(case["question"], task_id, proposal=task_id)


if __name__ == "__main__":
    unittest.main()
