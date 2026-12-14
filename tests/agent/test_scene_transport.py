import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from agent_framework.scene_transport import SceneTransport


SERVICE = "scene_review"
TOOL = "rs_inspect_pair_grid"
SERVER = """\
import json
import os
from pathlib import Path
import sys
import time

tool = "rs_inspect_pair_grid"
for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    response = {"jsonrpc": "2.0", "id": request["id"]}
    if request["method"] == "initialize":
        result = {"protocolVersion": request["params"]["protocolVersion"],
                  "capabilities": {"tools": {}}, "serverInfo": {"name": "fixture", "version": "1"}}
    elif request["method"] == "tools/list":
        result = {"tools": [{"name": tool, "inputSchema": {"type": "object"}}]}
    else:
        action = request["params"]["arguments"].get("image_before")
        if action == "timeout":
            time.sleep(15)
        if action == "cancel":
            marker = Path(request["params"]["arguments"]["image_after"])
            with marker.open("a", encoding="utf-8") as stream:
                stream.write(str(os.getpid()) + "\\n")
            time.sleep(6)
        if action == "protocol_error":
            response["error"] = {"code": -32603, "message": "internal fixture failure"}
        result = {"content": [], "isError": action == "tool_error",
                  "structuredContent": {"pid": os.getpid(),
                                        "has_secret": "DEEPSEEK_API_KEY" in os.environ,
                                        "has_unrelated": "SCENE_UNRELATED" in os.environ}}
    if "error" not in response:
        response["result"] = result
    print(json.dumps(response), flush=True)
"""


class TestSceneTransport(IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.work = self.root / "run1"
        self.work.mkdir()
        self.services = {SERVICE: {"command": sys.executable, "args": ["-I", "-c", SERVER],
                                   "tools": [TOOL], "env": {"DEEPSEEK_API_KEY": "test-only"}}}

    def records(self, directory):
        return [json.loads(path.read_text(encoding="utf-8"))
                for path in sorted((self.work / directory).glob("*.json"))]

    async def test_reuses_session_across_tasks_and_scrubs_process_env(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-parent", "SCENE_UNRELATED": "irrelevant"}):
            async with SceneTransport(self.services, work=self.work) as invoke:
                first = await asyncio.create_task(invoke(SERVICE, TOOL, {"image_before": "a"}))
                second = await asyncio.create_task(invoke(SERVICE, TOOL, {"image_before": "tool_error"}))
        self.assertIs(first["isError"], False)
        self.assertIs(second["isError"], True)
        self.assertEqual(first["structuredContent"], second["structuredContent"])
        self.assertFalse(first["structuredContent"]["has_secret"])
        self.assertFalse(first["structuredContent"]["has_unrelated"])
        records = self.records("mcp-calls")
        self.assertEqual([r["status"] for r in records], ["ok", "tool_error"])
        self.assertEqual([r["result"] for r in records], [first, second])
        process, = self.records("mcp-services")
        self.assertEqual(process["status"], "closed")
        self.assertGreaterEqual(process["startup_ms"], 0)

    async def test_allowlist_cross_run_output_and_reuse_are_rejected(self):
        async with SceneTransport(self.services, work=self.work) as invoke:
            with self.assertRaises(PermissionError):
                await invoke(SERVICE, "rs_review_change_mask", {})
            with self.assertRaises(PermissionError):
                await invoke("tinycd", TOOL, {})
            for bad_path in (self.root / "run2" / "job", self.work / "mcp-calls", Path("relative")):
                with self.assertRaises(ValueError):
                    await invoke(SERVICE, TOOL, {"output_dir": str(bad_path)})
        self.assertEqual(self.records("mcp-calls"), [])
        self.assertEqual(self.records("mcp-services"), [])
        with self.assertRaises(ValueError):
            async with SceneTransport(self.services, work=self.work):
                self.fail("reused another run")

    async def test_protocol_error_and_timeout_are_not_business_results(self):
        async with SceneTransport(self.services, work=self.work, timeout=12) as invoke:
            with self.assertRaises(RuntimeError):
                await invoke(SERVICE, TOOL, {"image_before": "protocol_error"})
            with self.assertRaises(TimeoutError):
                await invoke(SERVICE, TOOL, {"image_before": "timeout"})
            recovered = await invoke(SERVICE, TOOL, {"image_before": "ok"})
        self.assertIs(recovered["isError"], False)
        records = self.records("mcp-calls")
        self.assertEqual([r["status"] for r in records], ["technical_failure", "timeout", "ok"])
        self.assertIsNone(records[0]["result"])
        self.assertIsNone(records[1]["result"])

    async def test_cancellation_retires_worker_before_waiting_call(self):
        marker = self.work / "cancel-started"
        async with SceneTransport(self.services, work=self.work, timeout=12) as invoke:
            first = asyncio.create_task(
                invoke(SERVICE, TOOL, {"image_before": "cancel", "image_after": str(marker)}))
            async with asyncio.timeout(10):
                while not marker.exists() or not marker.stat().st_size:
                    await asyncio.sleep(0.02)
            second = asyncio.create_task(invoke(SERVICE, TOOL, {"image_before": "ok"}))
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            result = await second
        cancelled_pid, = marker.read_text(encoding="utf-8").splitlines()
        self.assertNotEqual(result["structuredContent"]["pid"], int(cancelled_pid))
        self.assertEqual([r["status"] for r in self.records("mcp-calls")], ["cancelled", "ok"])
        self.assertEqual(len(self.records("mcp-services")), 2)

    async def test_deadline_covers_stdio_context_entry(self):
        cleaned = asyncio.Event()

        @asynccontextmanager
        async def stalled_stdio(*args, **kwargs):
            try:
                await asyncio.sleep(60)
                yield
            finally:
                cleaned.set()

        with patch("agent_framework.scene_transport.stdio_client", stalled_stdio):
            async with SceneTransport(self.services, work=self.work, timeout=0.1) as invoke:
                with self.assertRaises(TimeoutError):
                    await invoke(SERVICE, TOOL, {})
                self.assertTrue(cleaned.is_set())
        self.assertEqual(self.records("mcp-calls")[0]["status"], "timeout")
        self.assertIsNone(self.records("mcp-services")[0]["startup_ms"])
