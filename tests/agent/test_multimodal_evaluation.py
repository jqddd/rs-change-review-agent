"""Full task coverage and state linkage checks; no API or model calls."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
import json
import tempfile
import zipfile
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agent_framework.multimodal_evaluation import manifest_cases, manifest_overviews
from agent_framework.routing_evaluation import expanded_cases, assess


class MultimodalTests(unittest.TestCase):
    def setUp(self):
        self.cases = manifest_cases(ROOT, ROOT / "A.png", ROOT / "B.png")

    def test_full_suite_has_twenty_tool_targets_and_thirty_cases(self):
        full = expanded_cases(ROOT, ROOT / "A.png", ROOT / "B.png") + self.cases
        targets = {name for case in full if case["expected_tool"] for name in case.get("expected_tools", [case["expected_tool"]])}
        self.assertEqual(len(full), 30)
        self.assertEqual(len({c["id"] for c in full}), 30)
        self.assertEqual(len(targets), 20)
        for case in self.cases:
            for tool in case.get("expected_tools", [case["expected_tool"]]):
                if tool:
                    self.assertNotIn(tool, case["question"])

    def test_manifest_paths_cannot_be_swapped_for_another_task(self):
        case = self.cases[0]
        invocation = {"tool": case["expected_tool"], "ok": True,
                      "arguments": {"analysis_manifest": str(ROOT / "wrong.json")}}
        result = {"status": "completed", "response": "done", "invocations": [invocation],
                  "events": [{"state": "SUCCESS"}]}
        self.assertFalse(assess(case, result)["strict_passed"])
        invocation["arguments"]["analysis_manifest"] = case["inputs"]["analysis_manifest"]
        self.assertTrue(assess(case, result)["strict_passed"])

    def test_online_chain_requires_order_actual_state_and_new_version(self):
        case = next(c for c in self.cases if c["id"] == "online_monitor_chain")
        old, new = str(ROOT / "old-state.json"), str(ROOT / "new-state.json")
        calls = [
            {"tool": case["expected_tools"][0], "ok": True,
             "arguments": {"analysis_manifest": case["inputs"]["initialization_manifest"]},
             "result": {"artifacts": [{"kind": "monitor_state", "path": old}]}},
            {"tool": case["expected_tools"][1], "ok": True,
             "arguments": {"analysis_manifest": case["inputs"]["update_manifest"], "state_path": old},
             "result": {"artifacts": [{"kind": "monitor_state", "path": new}]}}
        ]
        result = {"status": "completed", "response": "done", "invocations": calls,
                  "events": [{"state": "SUCCESS"}, {"state": "SUCCESS"}]}
        self.assertTrue(assess(case, result)["strict_passed"])
        bad = deepcopy(result)
        bad["invocations"].reverse()
        self.assertFalse(assess(case, bad)["strict_passed"])
        bad = deepcopy(result)
        bad["invocations"][1]["arguments"]["state_path"] = new
        self.assertFalse(assess(case, bad)["strict_passed"])
        bad = deepcopy(result)
        bad["invocations"][1]["result"]["artifacts"][0]["path"] = old
        self.assertFalse(assess(case, bad)["strict_passed"])

    def test_overview_keeps_paths_and_marks_partial_fields(self):
        parent = ROOT / "work/mcp-temp"
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent, prefix="overview-test-") as directory:
            directory = Path(directory)
            (directory / "policy.json").write_text('{}')
            with zipfile.ZipFile(directory / "series.npz", 'w') as archive:
                archive.writestr('qa.npy', b'unit-fixture')
            manifest = directory / "manifest.json"
            manifest.write_text(json.dumps({"task":"hidden_evaluator_hint", "series_path":"series.npz",
                "policy_path":"policy.json", "before":{"path":"before.tif","valid_mask":"valid.tif"}}))
            result = manifest_overviews({"analysis_manifest":str(manifest)})["analysis_manifest"]
            self.assertNotIn("task", result)
            self.assertTrue(result["overview_is_partial"])
            self.assertTrue(result["series_path_exists"])
            self.assertEqual(result["series_array_fields"], ['qa.npy'])
            self.assertEqual(result["before"]["valid_mask"], 'valid.tif')


if __name__ == "__main__":
    unittest.main()
