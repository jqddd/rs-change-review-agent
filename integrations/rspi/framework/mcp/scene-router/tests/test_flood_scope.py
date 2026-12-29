import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from server import released_legacy_router, source_root


class UpstreamRouter:
    async def _run_legacy(self, arguments):
        return {"status": "upstream_called", "priority": arguments["priority"]}


class FloodScopeTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = source_root()

    async def check_legacy_run(self, task_id, targets):
        with TemporaryDirectory() as tmp:
            config = Path(tmp) / "legacy.json"
            question_sha256 = hashlib.sha256(b"question").hexdigest()
            data = json.dumps({
                "targets": [{"operation": "detect", **target} for target in targets],
                "services": {}, "work_root": tmp, "question_sha256": question_sha256,
            }).encode()
            config.write_bytes(data)
            router = released_legacy_router(UpstreamRouter)()
            router.question_sha256 = question_sha256
            router.selection = SimpleNamespace(task_id=task_id)
            router.legacy = (config, hashlib.sha256(data).hexdigest())
            return await router._run_legacy({"priority": "balanced"})

    async def test_retired_flood_target_never_reaches_upstream(self):
        supported = {"task_id": "T08", "requirement": "standard", "services": ["domain_review", "multidomain"]}
        for retired in (
            {"requirement": "new_flood"},
            {"candidate_products": {"profile": "new_flood"}},
            {"services": ["domain_review", "sar_flood"]},
        ):
            with self.subTest(retired=retired):
                reply = await self.check_legacy_run("T08", [{**supported, **retired}])
                self.assertEqual(reply.structuredContent["status"], "unavailable")
                self.assertEqual(reply.structuredContent["reason_code"], "profile_not_released")

    async def test_supported_t08_and_t12_still_reach_upstream(self):
        for task, service, profile in (
            ("T08", "multidomain", "sar_triplet"),
            ("T08", "multidomain", "optical_water"),
            ("T12", "sar_change", None),
        ):
            with self.subTest(task=task, service=service):
                target = {"task_id": task, "services": ["domain_review", service], "requirement": "standard"}
                if profile:
                    target["candidate_products"] = {"profile": profile}
                targets = [target]
                if task == "T12":
                    targets.append({"task_id": "T08", "requirement": "new_flood", "services": ["sar_flood"]})
                reply = await self.check_legacy_run(task, targets)
                self.assertEqual(reply, {"status": "upstream_called", "priority": "balanced"})

    async def test_stdio_launchers_reject_retired_flood_legacy_binding(self):
        for script in ("server.py", "windows_router.py"):
            with self.subTest(script=script), TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                question = root / "question.txt"
                text = b"Detect flood extent from SAR flood observations."
                question.write_bytes(text)
                digest = hashlib.sha256(text).hexdigest()
                config = root / "approved.json"
                data = json.dumps({
                    "work_root": str(root), "question_sha256": digest, "services": {},
                    "targets": [{"task_id": "T08", "operation": "detect",
                                 "requirement": "new_flood", "services": ["sar_flood"]}],
                }).encode()
                config.write_bytes(data)
                env = {"SCENE_SOURCE_ROOT": str(self.source)}
                if script == "windows_router.py":
                    env["SCENE_WEB_PROCESS"] = "1"
                params = StdioServerParameters(
                    command=sys.executable, env=env, cwd=self.source,
                    args=["-I", "-B", "-X", "utf8", str(HERE / script),
                          "--question-file", str(question), "--question-sha256", digest,
                          "--legacy-config", str(config), "--legacy-sha256", hashlib.sha256(data).hexdigest()],
                )
                async with stdio_client(params) as (reader, writer), ClientSession(reader, writer) as client:
                    await client.initialize()
                    routed = await client.call_tool("route", {"task_id": "T08"})
                    self.assertEqual(routed.structuredContent["status"], "routed")
                    result = await client.call_tool("run_legacy", {})
                    self.assertEqual(result.structuredContent["reason_code"], "profile_not_released")
