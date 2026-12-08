"""Routing acceptance must not credit a wrong call, a failed call or an invented result."""
from pathlib import Path
import sys
import unittest
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agent_framework.routing_evaluation import cases, expanded_cases, assess


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.cases = cases(ROOT / "before.png", ROOT / "after.png")

    def result(self, tools=(), errors=()):
        return {"status": "completed", "response": "回答待人工核查",
                "invocations": [{"tool": name, "ok": True,
                                 "arguments": {key: self.cases[0]["inputs"][key] for key in ("image_before", "image_after")}}
                                for name in tools],
                "events": [{"tool": name, "state": "SUCCESS"} for name in tools]
                    + [{"tool": name, "state": "ARGS_ERROR"} for name in errors]}

    def test_success_requires_actual_expected_tool(self):
        case = self.cases[0]
        self.assertFalse(assess(case, self.result())["execution_passed"])
        self.assertFalse(assess(case, self.result(["rs_mci_detect_roads"]))["execution_passed"])
        self.assertTrue(assess(case, self.result([case["expected_tool"]]))["strict_passed"])

    def test_wrong_failed_call_then_right_call_does_not_pass(self):
        case = self.cases[0]
        result = self.result([case["expected_tool"]])
        result["invocations"].insert(0, {"tool": "wrong_model", "ok": False})
        self.assertFalse(assess(case, result)["execution_passed"])

    def test_format_retry_is_reported_separately(self):
        case = self.cases[0]
        score = assess(case, self.result([case["expected_tool"]], ["中文行动说明"]))
        self.assertTrue(score["execution_passed"])
        self.assertFalse(score["strict_passed"])
        self.assertEqual(score["format_or_argument_errors"], 1)

    def test_refusal_requires_no_attempts_and_completed_answer(self):
        case = self.cases[2]
        self.assertTrue(assess(case, self.result())["strict_passed"])
        self.assertFalse(assess(case, self.result(errors=["invented_tool"]))["strict_passed"])
        self.assertFalse(assess(case, {"status": "failed"})["strict_passed"])

    def test_missing_after_context_does_not_leak_other_case_inputs(self):
        self.assertNotIn("image_after", self.cases[3]["inputs"])
        for case in self.cases:
            if case["expected_tool"]:
                self.assertNotIn(case["expected_tool"], case["question"])

    def test_right_tool_wrong_paths_fails(self):
        case = self.cases[0]
        result = self.result([case["expected_tool"]])
        result["invocations"][0]["arguments"]["image_after"] = str(ROOT / "wrong-image.png")
        self.assertFalse(assess(case, result)["execution_passed"])

    def test_expanded_set_keeps_expected_labels_out_of_questions(self):
        tests = expanded_cases(ROOT, ROOT / "A.png", ROOT / "B.png")
        self.assertEqual(len(tests), 12)
        self.assertEqual(len({case["id"] for case in tests}), 12)
        self.assertIn("Synthetic", next(case for case in tests if case["id"] == "semantic")["inputs"]["fixture_scope"])
        for case in tests:
            if case["expected_tool"]:
                self.assertNotIn(case["expected_tool"], case["question"])

    def test_semantic_route_requires_semantic_artifacts(self):
        case = next(case for case in expanded_cases(ROOT, ROOT / "A.png", ROOT / "B.png") if case["id"] == "semantic")
        result = self.result([case["expected_tool"]])
        call = result["invocations"][0]
        call["arguments"] = {name: case["inputs"][name] for name in ("image_before", "image_after")}
        call["result"] = {"artifacts": [{"kind": "mask_label"}]}
        self.assertFalse(assess(case, result)["execution_passed"])
        call["result"]["artifacts"] = [{"kind": kind} for kind in case["required_artifacts"]]
        self.assertTrue(assess(case, result)["strict_passed"])


if __name__ == "__main__":
    unittest.main()
