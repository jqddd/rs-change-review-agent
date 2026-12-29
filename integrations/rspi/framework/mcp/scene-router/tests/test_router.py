import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from bind import checked_weight
from server import checked, local, source_root, with_pixel_units


class BoundaryTests(unittest.TestCase):
    def test_spectral_catalog_is_complete_and_task_neutral(self):
        source_root()
        from mcp_services.scene_router.server import _tools
        from server import release_tools

        tools = _tools()
        route = next(t for t in tools if t.name == "route")
        allowed = [v for v in route.inputSchema["properties"]["task_id"]["enum"] if v != "T13"]
        released = next(t for t in release_tools(tools) if t.name == "route")
        self.assertEqual(released.inputSchema["properties"]["task_id"]["enum"], allowed)
        self.assertNotIn("T13", released.description)
        self.assertRegex(released.description, r"T03 [^,]+混合地物的多波段反射率光谱筛查")
        self.assertRegex(released.description, r"T06 [^,]+耕地的多波段反射率光谱筛查")
        self.assertRegex(released.description, r"T15 [^,]+独立的光谱向量变化分析")

    def test_pixel_units_only_when_reported(self):
        source_root()
        from mcp_services.scene_c.server import _result

        receipt = _result({"status": "delivered", "valid_pixels": 16, "candidate_pixels": 0})
        result = with_pixel_units(receipt)
        self.assertEqual(result.structuredContent["coordinate_frame"], "pixel")
        self.assertEqual(result.structuredContent["units"], {"valid_pixels": "pixel", "candidate_pixels": "pixel"})
        self.assertEqual(json.loads(result.content[0].text), result.structuredContent)
        for data in ({"status": "delivered"}, {"status": "failed", "valid_pixels": 16}):
            original = _result(data)
            self.assertIs(with_pixel_units(original), original)

    def test_digest_and_weight(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            file = root / "example"
            entry = {"path": file.name, "sha256": hashlib.sha256(b"original").hexdigest()}
            with self.assertRaisesRegex(ValueError, "weights/README.md"):
                checked_weight(root, entry)
            file.write_bytes(b"original")
            self.assertEqual(checked_weight(root, entry), file)
            file.write_bytes(b"modified")
            with self.assertRaises(ValueError):
                checked_weight(root, entry)
            with self.assertRaises(ValueError):
                checked(file, entry["sha256"])
            for path in ("relative", root / ".." / root.name, "//example/share/file"):
                with self.assertRaises(ValueError):
                    local(path)


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_excluded_request(self):
        await self.check_request("请比较异构影像的变化", excluded=True)

    async def test_mixed_sensors(self):
        await self.check_request("比较一张 SAR 影像和一张光学影像，检测地表变化", excluded=True)

    async def test_locked_request(self):
        await self.check_request("不要做T13，找出两期光学影像里的混合地物二值变化候选，圈出发生变化的区域。")

    async def check_request(self, question, excluded=False):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            q = root / "question.txt"
            q.write_text(question, encoding="utf-8")
            digest = hashlib.sha256(q.read_bytes()).hexdigest()
            config = root / "approved.json"
            config.write_text(json.dumps(dict(question_sha256=digest, services={}, targets=[],
                                              work_root=tmp)), encoding="utf-8")
            params = StdioServerParameters(
                command=sys.executable, env={"SCENE_SOURCE_ROOT": os.environ["SCENE_SOURCE_ROOT"]},
                args=["-I", "-B", str(HERE / "server.py"), "--question-file", str(q),
                      "--question-sha256", digest, "--legacy-config", str(config),
                      "--legacy-sha256", hashlib.sha256(config.read_bytes()).hexdigest()])
            async with stdio_client(params) as (r, w), ClientSession(r, w) as client:
                await client.initialize()
                tools = {t.name: t for t in (await client.list_tools()).tools}
                self.assertEqual(set(tools), {"route", "run_legacy"})
                self.assertTrue(tools["route"].annotations.readOnlyHint)
                self.assertTrue(tools["run_legacy"].annotations.destructiveHint)
                self.assertTrue((await client.call_tool("run_legacy", {})).isError)
                self.assertTrue((await client.call_tool("detect", {})).isError)
                self.assertNotIn("T13", tools["route"].model_dump_json())
                self.assertNotIn("异构影像变化", tools["route"].description)
                if excluded:
                    for task in ("unknown", "T12", "T03"):
                        reply = await client.call_tool("route", {"task_id": task})
                        self.assertEqual(reply.structuredContent["reason"], "unsupported_task")
                    self.assertTrue((await client.call_tool("run_legacy", {})).isError)
                    return
                excluded_route = await client.call_tool("route", {"task_id": "T13"})
                self.assertEqual(excluded_route.structuredContent["status"], "unavailable")
                self.assertTrue((await client.call_tool("run_legacy", {})).isError)
                rejected = await client.call_tool("route", {"task_id": "private-input"})
                self.assertTrue(rejected.isError)
                self.assertNotIn("private-input", rejected.model_dump_json())
                self.assertIn("invalid_action_parameters", rejected.model_dump_json())
                self.assertTrue((await client.call_tool("route", {"task_id": "T03", "path": tmp})).isError)
                route = await client.call_tool("route", {"task_id": "T03"})
                self.assertEqual(route.structuredContent["status"], "routed")
                rejected = await client.call_tool("run_legacy", {"priority": "private-input"})
                self.assertTrue(rejected.isError)
                self.assertNotIn("private-input", rejected.model_dump_json())
                config.write_text("{}", encoding="utf-8")
                result = await client.call_tool("run_legacy", {})
                self.assertEqual(result.structuredContent["reason_code"], "configuration_digest_mismatch")
                self.assertTrue((await client.call_tool("run_legacy", {})).isError)
