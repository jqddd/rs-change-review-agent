"""Regression tests for the host-pinned handoff using the actual adaptive policy."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import AsyncMock, patch

from agent_framework.mcp_bridge import MCPBridge
from agent_framework.scene_legacy import run_legacy


SELECT = "rs_select_change_tools"
ROAD = "rs_mci_detect_roads"
FOREST = "rs_forestchat_detect_forest_changes"
BURN = "rs_dnbr_detect_burn_changes"
PRITHVI = "rs_prithvi_segment_burn_scars"
BUILDING = "rs_mci_detect_buildings"


def pin(path):
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


class BridgeStub:
    def __init__(self, services, run_dir, *, device, quiet):
        self.services = services
        self.run_dir = run_dir
        self.quiet = quiet
        self.invocations = []
        self.precheck_status = "precheck_passed"
        self.after_selection = lambda: None
        self.tools = {}

    def discover(self):
        exposed = {"domain_review": [SELECT], "mci_road": [ROAD, BUILDING], "forest_change": [FOREST],
                   "burn_change": [BURN], "prithvi_burn": [PRITHVI]}
        self.tools = {tool: {"server": service, "input_schema": {}}
                      for service in self.services for tool in exposed[service]}

    def invoke(self, tool, arguments):
        record = {"tool": tool, "arguments": arguments, "ok": True}
        self.invocations.append(record)
        if tool == SELECT:
            diagnostics = {"task_id": arguments["task_id"], "operation": arguments["operation"],
                           "candidates": [{"tool": t, "status": self.precheck_status} for t in self.tools
                                          if t != SELECT],
                           "input_evidence": [pin(Path(arguments[key])) for key in
                                              ("image_before", "image_after", "analysis_manifest")
                                              if key in arguments]}
            record["result"] = {"diagnostics": diagnostics}
            self.after_selection()
        else:
            artifacts = []
            verified = []
            for kind in ("mask_label", "run_record", "dnbr"):
                path = self.run_dir / f"{kind}.txt"
                path.write_text(kind, encoding="utf-8")
                artifacts.append({"kind": kind, "path": str(path)})
                verified.append(pin(path))
            record["result"] = {"diagnostics": {"valid_pixels": 5, "candidate_pixels": 2},
                                "artifacts": artifacts, "summary": "private path is " + str(self.run_dir)}
            record["verified_artifacts"] = verified
        return record


class SceneLegacyTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.work = self.root / "private-runs"
        self.work.mkdir()
        self.before = self.root / "before.png"
        self.after = self.root / "after.png"
        self.before.write_bytes(b"first timestamp")
        self.after.write_bytes(b"second timestamp")
        pair = {"before": pin(self.before), "after": pin(self.after)}
        manifest = self.root / "manifest.json"
        self.asset = self.root / "scene.tif"
        self.asset.write_bytes(b"original asset")
        manifest.write_text('{"before":{"path":"scene.tif"}}', encoding="utf-8")
        self.question_sha = sha256("检索本次对应的变化候选".encode()).hexdigest()
        self.config = {"work_root": str(self.work), "question_sha256": self.question_sha,
                       "services": {name: {} for name in ("domain_review", "mci_road", "forest_change",
                                                          "burn_change", "prithvi_burn")},
                       "targets": [
                           {"task_id": "T02", "operation": "detect", "requirement": "standard",
                            "services": ["domain_review", "mci_road"], "inputs": pair},
                           {"task_id": "T05", "operation": "detect", "requirement": "standard",
                            "services": ["domain_review", "forest_change"], "inputs": pair},
                           {"task_id": "T09", "operation": "detect", "requirement": "standard",
                            "services": ["domain_review", "burn_change", "prithvi_burn"],
                            "inputs": {"manifest": pin(manifest)}, "assets": [pin(self.asset)]},
                       ]}
        self.config_path = self.root / "deployment.json"
        self.bridges = []
        self.precheck_status = "precheck_passed"
        self.after_selection = lambda: None
        test = self

        class TestBridge(BridgeStub):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.precheck_status = test.precheck_status
                self.after_selection = test.after_selection
                test.bridges.append(self)

        self.patch = patch("agent_framework.mcp_bridge.MCPBridge", TestBridge)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def run_locked(self, task="T02", operation="detect", requirement="standard", priority="balanced", digest=None,
                   question_sha=None, cancel_event=None):
        self.config_path.write_text(json.dumps(self.config), encoding="utf-8")
        return run_legacy(self.config_path, digest or pin(self.config_path)["sha256"], task, operation,
                          requirement, priority, question_sha256=question_sha or self.question_sha,
                          cancel_event=cancel_event)

    def test_selects_only_locked_service_and_uses_ordered_snapshots(self):
        road = self.run_locked(priority="precision")
        forest = self.run_locked(task="T05")
        self.assertEqual((road["status"], forest["status"]), ("delivered", "delivered"))
        self.assertEqual((road["tool_calls"], road["valid_pixels"], road["candidate_pixels"]), (2, 5, 2))
        self.assertEqual([list(b.services) for b in self.bridges],
                         [["domain_review", "mci_road"], ["domain_review", "forest_change"]])
        first, second = self.bridges
        self.assertNotEqual(first.run_dir, second.run_dir)
        self.assertTrue(first.quiet)
        self.assertEqual([row["tool"] for row in first.invocations], [SELECT, ROAD])
        self.assertEqual([row["tool"] for row in second.invocations], [SELECT, FOREST])
        self.assertNotIn(BUILDING, first.invocations[0]["arguments"]["available_tools"])
        for role, original in [("before", self.before), ("after", self.after)]:
            path = Path(first.invocations[1]["arguments"][f"image_{role}"])
            self.assertEqual(path.parent, first.run_dir)
            self.assertEqual(path.read_bytes(), original.read_bytes())
        self.assertNotIn(str(self.work), json.dumps(road))
        self.assertNotIn(str(self.before), json.dumps(road))

    def test_rejects_illegal_task_operation_or_requirement_before_discovery(self):
        self.assertEqual(self.run_locked(task="T01")["status"], "rejected")
        self.assertEqual(self.run_locked(operation="point")["reason_code"], "operation_not_approved")
        self.assertEqual(self.run_locked(requirement="dnbr")["reason_code"], "requirement_not_approved")
        self.assertEqual(self.run_locked(priority="private-path")["priority"], None)
        self.assertEqual(self.bridges, [])

    def test_absent_deployment_does_not_fall_back(self):
        self.assertTrue(self.before.is_file() and self.after.is_file())
        self.config["targets"].pop(0)
        response = self.run_locked(task="T02")
        self.assertEqual((response["status"], response["reason_code"], response["tool_calls"]),
                         ("unavailable", "backend_unavailable", 0))
        self.assertEqual(list(self.work.iterdir()), [])
        self.assertEqual(run_legacy(None, None, "T02", "detect", "standard", "balanced",
                                    question_sha256=self.question_sha)["status"], "unavailable")
        self.assertEqual(self.bridges, [])

    def test_missing_input_is_distinct_from_absent_deployment(self):
        self.after.unlink()
        response = self.run_locked(task="T02")
        self.assertEqual((response["status"], response["reason_code"], response["tool_calls"]),
                         ("needs_input", "input_unavailable", 0))
        self.assertEqual(self.bridges, [])
        self.assertEqual(list(self.work.iterdir()), [])

    def test_wrong_config_digest_or_swapped_input_is_rejected(self):
        self.assertEqual(self.run_locked(digest="0" * 64)["reason_code"], "configuration_digest_mismatch")
        self.config["targets"][0]["inputs"]["before"]["path"] = str(self.after)
        self.assertEqual(self.run_locked()["reason_code"], "input_digest_mismatch")
        self.assertEqual(self.bridges, [])

    def test_wrong_service_binding_is_rejected_before_discovery(self):
        self.config["targets"][0]["services"].append("forest_change")
        self.assertEqual(self.run_locked()["status"], "rejected")
        self.assertEqual(self.bridges, [])

    def test_weight_shortage_and_bad_input_are_distinct(self):
        self.precheck_status = "unavailable"
        self.assertEqual(self.run_locked()["status"], "unavailable")
        self.precheck_status = "incompatible"
        self.assertEqual(self.run_locked()["status"], "needs_input")

    def test_multiple_eligible_candidates_require_old_planner(self):
        response = self.run_locked(task="T09")
        self.assertEqual((response["status"], response["reason_code"]), ("needs_review", "planner_required"))
        self.assertEqual([row["tool"] for row in self.bridges[0].invocations], [SELECT])

    def test_question_digest_and_unique_task_approval(self):
        self.assertEqual(self.run_locked(question_sha="0" * 64)["reason_code"], "question_digest_mismatch")
        self.config["targets"].append(dict(self.config["targets"][0], operation="point"))
        self.assertEqual(self.run_locked()["reason_code"], "invalid_deployment_configuration")
        self.assertEqual(self.bridges, [])

    def test_missing_operation_and_requirement_use_the_unique_approval(self):
        response = self.run_locked(operation=None, requirement=None)
        self.assertEqual((response["status"], response["operation"], response["requirement"]),
                         ("delivered", "detect", "standard"))

    def test_asset_replaced_after_selection_blocks_detector(self):
        self.config["targets"][2]["services"].remove("prithvi_burn")
        self.after_selection = lambda: self.asset.write_bytes(b"replaced asset")
        response = self.run_locked(task="T09")
        self.assertEqual((response["reason_code"], response["tool_calls"]), ("input_digest_mismatch", 1))
        self.assertEqual([row["tool"] for row in self.bridges[0].invocations], [SELECT])

    def test_unbound_manifest_asset_blocks_discovery(self):
        self.config["targets"][2]["assets"] = []
        self.assertEqual(self.run_locked(task="T09")["reason_code"], "manifest_asset_binding_mismatch")
        self.assertEqual(self.bridges, [])

    def test_cancelled_worker_never_starts_next_call(self):
        cancelled = Event()
        self.after_selection = cancelled.set
        response = self.run_locked(cancel_event=cancelled)
        self.assertEqual((response["reason_code"], response["tool_calls"]), ("legacy_cancelled", 1))
        self.assertEqual([row["tool"] for row in self.bridges[0].invocations], [SELECT])
        self.assertEqual(self.run_locked(cancel_event=cancelled)["tool_calls"], 0)
        self.assertEqual(len(self.bridges), 1)


class DiscoveryLoggingTests(unittest.TestCase):
    def test_default_banner_and_quiet_discovery(self):
        with TemporaryDirectory() as private:
            for quiet in (False, True):
                bridge = MCPBridge({"domain_review": {}}, Path(private), quiet=quiet)
                bridge._discover_one = AsyncMock(return_value=[])
                capture = StringIO()
                with redirect_stdout(capture):
                    bridge.discover()
                self.assertEqual(bool(capture.getvalue()), not quiet)
                bridge._discover_one.assert_awaited_once_with("domain_review")


if __name__ == "__main__":
    unittest.main()
