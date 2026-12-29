"""Run against the pinned source, without a deployment, credentials or weights."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mcp import types

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from server import annotate, checked_backends
from prepare import asset_paths, digest, interpreter, source_root

source_root()
from mcp_services.scene_c.server import WebJobs, create_server


class Contract(unittest.IsolatedAsyncioTestCase):
    def test_venv_interpreter_path(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "venv-python"
            with self.assertRaises(ValueError):
                interpreter(path)
            try:
                path.symlink_to(sys.executable)
            except OSError:
                # Windows may disallow symlink creation without developer mode.
                path.touch()
            with patch.object(Path, "resolve", side_effect=AssertionError):
                self.assertEqual(interpreter(path), str(path.absolute()))

    def test_optional_backend_in_later_approval(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pins = []
            for name in ("tinycd", "tinycd_whu"):
                weight = root / (name + ".pth")
                weight.touch()
                path = root / (name + ".json")
                path.write_text(json.dumps({"backends": {name: {"checkpoint": str(weight)}}}))
                pins.append({"path": str(path), "sha256": digest(path)})
            for config in ({"approved_jobs": pins},
                           {"approved_jobs": pins[:1], "screening_deployment": pins[1]}):
                self.assertEqual(checked_backends(config, root), {"tinycd", "tinycd_whu"})
            weight.unlink()
            with self.assertRaisesRegex(ValueError, "tinycd_whu.pth"):
                checked_backends(config, root)

    def test_template(self):
        config = json.loads((HERE / "mcp.example.json").read_bytes())
        self.assertEqual(config["mcpServers"]["scene-c"]["exposure"], "deferred")
        self.assertFalse(config["autoEnableCodemode"])

    def test_missing_weight(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"RSPI_MCP_WEIGHTS_DIR": tmp}):
            with self.assertRaisesRegex(ValueError, "levir_best.pth.*weights/README.md"):
                asset_paths()

    async def test_tools_and_paths(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "web.json"
            path.write_text(json.dumps(dict(project_root=str(path.parent), approved_jobs=[])), "utf8")
            jobs = WebJobs(path, digest(path))
            approved = {"tinycd", "schanger", "fotbcd_hybridsiam", "schanger_plus", "mci", "gz_dminet", "bandon_tinycd"}
            handlers = annotate(create_server(web_jobs=jobs), backends=approved).request_handlers
            tools = (await handlers[types.ListToolsRequest](types.ListToolsRequest())).root.tools
            self.assertEqual({tool.name for tool in tools},
                             {"start", "inspect", "detect", "review", "statistics", "diagnose"})
            for tool in tools:
                self.assertTrue(tool.annotations.destructiveHint)
                self.assertFalse(tool.annotations.readOnlyHint)
            backend = next(tool for tool in tools if tool.name == "detect")
            default_backends = backend.inputSchema["properties"]["backend"]["enum"]
            self.assertCountEqual(default_backends, approved)
            self.assertNotIn("tinycd_whu", default_backends)
            whu_handlers = annotate(create_server(web_jobs=jobs), backends=approved | {"tinycd_whu"}).request_handlers
            whu_tools = (await whu_handlers[types.ListToolsRequest](types.ListToolsRequest())).root.tools
            whu_detect = next(tool for tool in whu_tools if tool.name == "detect")
            self.assertCountEqual(whu_detect.inputSchema["properties"]["backend"]["enum"],
                                  [*default_backends, "tinycd_whu"])
            for bad in ("inputs/../web.json", str(path), "outputs/file.png", "inputs\\file.png"):
                params = types.CallToolRequestParams(name="start", arguments={
                    "attachments": [bad, "inputs/b.png"]})
                request = types.CallToolRequest(params=params)
                result = (await handlers[types.CallToolRequest](request)).root
                self.assertEqual(result.structuredContent["reason"], "invalid_upload_path")
                self.assertEqual(result.structuredContent["coordinate_frame"], "pixel")
            self.assertFalse((path.parent / "outputs").exists())
