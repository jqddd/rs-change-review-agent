import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import publish, source_root


class WebExportTests(unittest.TestCase):
    def setUp(self):
        source_root()
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.run = self.root / "legacy-test"
        self.project = self.root / "project"
        self.project.mkdir()
        self.art = self.run / "artifacts"
        self.art.mkdir(parents=True)

    def export(self, items):
        deliveries = [dict(tool="monitor", summary="test", artifacts=files) for files in items]
        (self.run / "adaptive_result.json").write_text(json.dumps(
            dict(status="completed", deliveries=deliveries)), encoding="utf8")
        reply = SimpleNamespace(isError=False, structuredContent=dict(status="delivered", delivery_count=len(items)))
        return publish(reply, self.root, self.project).structuredContent

    def test_monitor_arrays_are_exported_with_their_state(self):
        arrays = self.art / "arrays.npz"
        arrays.write_bytes(b"test")
        state = self.art / "monitor_state.json"
        state.write_text(json.dumps(dict(arrays_path=str(arrays),
                                        arrays_sha256=hashlib.sha256(b"test").hexdigest())))
        result = self.export([dict(monitor_state=str(state), monitor_arrays=str(arrays))] * 2)
        self.assertEqual(result["status"], "delivered")
        for item in result["results"]:
            files = item["files"]
            exported = json.loads((self.project / files["monitor_state"]).read_text(encoding="utf8"))
            self.assertEqual(Path(exported["arrays_path"]), self.project / files["monitor_arrays"])
            self.assertEqual(Path(exported["arrays_path"]).read_bytes(), b"test")

    def test_outside_file_stops_export_and_removes_partial_results(self):
        mask = self.art / "mask.png"
        mask.write_bytes(b"mask")
        result = self.export([dict(mask_label=str(mask)), dict(mask_label=str(__file__))])
        self.assertEqual(result["reason_code"], "web_export_failed")
        self.assertEqual(list((self.project / "outputs").iterdir()), [])
