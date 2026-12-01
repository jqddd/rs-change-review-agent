"""Exercise the structured receipt through the same bridge used by the Agent."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zlib
import struct
import random

from agent_framework.evidence_gates import corroborate_quality
from agent_framework.mcp_bridge import MCPBridge, ROOT


def write_rgb(path, pixels):
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data)))

    header = struct.pack(">IIBBBBB", 256, 256, 8, 2, 0, 0, 0)
    lines = b"".join(b"\0" + pixels[i:i + 768] for i in range(0, len(pixels), 768))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
                     chunk(b"IDAT", zlib.compress(lines)) + chunk(b"IEND", b""))


class ClarityStdioTest(unittest.TestCase):
    def test_discovery_and_quality_receipt_on_textured_and_flat_images(self):
        service = ROOT / "mcp_services" / "clarity"
        python = service / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not python.is_file():
            self.skipTest("optional clarity MCP environment is not installed")
        config = {"clarity": {"command": str(python), "args": [str(service / "server.py")]}}
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            bridge = MCPBridge(config, folder)
            self.assertTrue(bridge.discover()["clarity_inspect"]["output_schema"])
            pair = {side: str(folder / (side + ".png")) for side in ("before", "after")}
            textured = random.Random(2026).randbytes(256 * 256 * 3)
            write_rgb(Path(pair["before"]), textured)
            for pixels, acceptable in ((textured, True), (bytes([64]) * len(textured), False)):
                write_rgb(Path(pair["after"]), pixels)
                facts = {}
                flow = corroborate_quality(pair, {"heuristic_flags": ["after.low_laplacian_variance_screening"]},
                                           {"clarity_available": True}, facts)
                tool, args = next(flow)
                call = bridge.invoke(tool, args)
                self.assertTrue(call["ok"], call)
                with self.assertRaises(StopIteration) as stopped:
                    flow.send(call["result"])
                self.assertEqual(bool(stopped.exception.value), acceptable)
                self.assertEqual(facts["input_clarity"]["accepted"], acceptable)
