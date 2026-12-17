from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch

from mcp.shared.memory import create_connected_server_and_client_session

from agent_framework import scene_runtime
from mcp_services.scene_c.server import create_server
from mcp_services.scene_c.web_jobs import WebJobs


def _write_pinned_json(path, value):
    content = json.dumps(value).encode("utf-8")
    path.write_bytes(content)
    return sha256(content).hexdigest()


class _Scene:
    def __init__(self, _invoke, *, request, registration, backends, work, attempt, assist_statistics, web_mode):
        assert web_mode == {"approved-1": "quick", "approved-2": "strict"}[request["id"]]
        self.request = request
        self.work = work
        assert registration["manifest_sha256"] == request["manifest_sha256"]
        assert assist_statistics is True
        self.reply = {"outcome": "incomplete", "reason": "inputs_inspected"}

    def result(self):
        return self.reply.copy()

    async def act(self, action, **_arguments):
        if action == "review":
            delivery = self.work / "customer-delivery"
            delivery.mkdir()
            (delivery / "receipt.txt").write_text(Path(self.request["after"]).name, encoding="utf-8")
            self.reply = {"outcome": "authorized_estimate", "reason": "delivered",
                          "public_delivery": True, "changed_pixels": 3}
        return self.result()


class SceneWebJobsTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        (self.root / "inputs").mkdir()
        approvals = []
        for index in (1, 2):
            binding = {"id": f"approved-{index}", "target": [0, 0, 256, 256], "declared_source": "s2looking",
                       "intent": "estimate_allowed", "manifest_sha256": sha256(f"manifest-{index}".encode()).hexdigest()}
            uploads = {}
            for role in ("before", "after"):
                path = self.root / "inputs" / f"{index}-{role}.png"
                data = f"{index}-{role}".encode()
                path.write_bytes(data)
                uploads[role] = str(path)
                binding[f"{role}_sha256"] = sha256(data).hexdigest()
            approval_path = self.root / f"approved-{index}.json"
            digest = _write_pinned_json(approval_path, {
                "request": {**binding, **uploads}, "registration": {**binding, "source": "s2looking"},
                "services": {}, "backends": {}, "attempt": 2, "assist_statistics": False,
                "work": str(self.root / "consumed-run"),
            })
            approvals.append({"path": str(approval_path), "sha256": digest})
        self.config = self.root / "web-config.json"
        self.digest = _write_pinned_json(self.config, {"project_root": str(self.root), "approved_jobs": approvals})

    async def test_discovery_and_invalid_uploads_do_not_open_a_job(self):
        jobs = WebJobs(self.config, self.digest)
        server = create_server(web_jobs=jobs)
        async with create_connected_server_and_client_session(server) as client:
            tools = {tool.name: tool.inputSchema for tool in (await client.list_tools()).tools}
            self.assertEqual(tools["start"]["required"], ["attachments"])
            self.assertEqual(tools["inspect"]["required"], ["job_id"])
            for attachments, reason in (
                (["inputs/1-before.png"], "missing_second_epoch"),
                (["inputs/1-after.png", "inputs/1-before.png"], "not_temporal_pair"),
                (["inputs/1-before.png", "inputs/2-after.png"], "source_registration_missing"),
                (["inputs/1-before.png", "inputs/../approved-1.json"], "invalid_upload_path"),
            ):
                with self.subTest(attachments=attachments):
                    result = await client.call_tool("start", {"attachments": attachments})
                    self.assertEqual(result.structuredContent,
                                     {"outcome": "diagnosis", "reason": reason, "public_delivery": False})
        self.assertFalse((self.root / "outputs").exists())

    async def test_web_statistics_uses_only_job_id_and_recognizes_previous_measures(self):
        jobs = AsyncMock(spec=WebJobs)
        jobs.act.return_value = {"outcome": "incomplete", "reason": "statistics_measured"}
        async with create_connected_server_and_client_session(create_server(web_jobs=jobs)) as client:
            schema = next(t.inputSchema for t in (await client.list_tools()).tools if t.name == "statistics")
            self.assertEqual(list(schema["properties"]), ["job_id"])
            self.assertEqual(schema["required"], ["job_id"])
            for args in ({}, {"questions": {"building": ["pixels", "regions"]}},
                         {"questions": {"pixel_measures": ["changed_pixels", "change_ratio"],
                                        "region_measures": ["region_count"]}}):
                result = await client.call_tool("statistics", {"job_id": "current", **args})
                self.assertFalse(result.isError)
                jobs.act.assert_awaited_once_with("current", "statistics", {})
                jobs.act.reset_mock()
            for args in ({"questions": {"building": ["area"]}}, {"questions": None}, {"extra": 1}):
                result = await client.call_tool("statistics", {"job_id": "current", **args})
                self.assertTrue(result.isError)
                jobs.act.assert_not_awaited()

    async def test_two_upload_pairs_keep_signed_jobs_and_public_receipts_separate(self):
        jobs = WebJobs(self.config, self.digest)
        self.addAsyncCleanup(jobs.close)
        server = create_server(web_jobs=jobs)
        receipts = []
        with patch.object(scene_runtime, "SceneSession", _Scene):
            async with create_connected_server_and_client_session(server) as client:
                for index in (1, 2):
                    attachments = [f"inputs/{index}-{role}.png" for role in ("before", "after")]
                    opened = await client.call_tool("start", {"attachments": attachments,
                                                              "mode": "quick" if index == 1 else "strict"})
                    job_id = opened.structuredContent["job_id"]
                    receipt = (await client.call_tool("review", {"job_id": job_id})).structuredContent
                    self.assertTrue(receipt["public_delivery"])
                    delivery = self.root / receipt["delivery_dir"]
                    self.assertEqual((delivery / "receipt.txt").read_text(encoding="utf-8"), f"{index}-after.png")
                    result_path = self.root / receipt["result_path"]
                    result = json.loads(result_path.read_text(encoding="utf-8"))
                    self.assertEqual(result["request_id"], f"approved-{index}")
                    job_path = result_path.parent.parent / "job.json"
                    self.assertEqual(result["job_sha256"], sha256(job_path.read_bytes()).hexdigest())
                    receipts.append(receipt)
                stale = await client.call_tool("detect", {"job_id": receipts[0]["job_id"], "backend": "schanger"})
                self.assertEqual(stale.structuredContent["reason"], "web_job_inactive")
        self.assertNotEqual(receipts[0]["delivery_dir"], receipts[1]["delivery_dir"])
        self.assertFalse((self.root / "consumed-run").exists())

    def test_web_config_requires_an_independently_matching_pin(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            WebJobs(self.config, "0" * 64)
