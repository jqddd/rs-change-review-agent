import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from bind import bind


class BindingTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = root = Path(temporary.name).resolve()
        question = root / "question.txt"
        question.write_text("Find the changes.", encoding="utf-8")
        config = patch.dict(os.environ, {"RSPI_MCP_WEIGHTS_DIR": str(root)})
        config.start()
        self.addCleanup(config.stop)
        self.args = SimpleNamespace(
            question_file=question, before=root / "before.png", after=root / "after.png",
            work_root=root, detector_python=Path(sys.executable), task_id=None,
            confirm_alignment=True,
        )

    def pair(self, side):
        Image.new("RGB", (side, side), "black").save(self.args.before)
        Image.new("RGB", (side, side), "white").save(self.args.after)

    def approved(self):
        with patch("bind.checked_weight", side_effect=lambda root, record: root / record["path"]) as check:
            result = bind(self.args)
        request = result.parent / "approved.json"
        entry = json.loads(result.read_text("utf-8"))["mcpServers"]["scene-router"]
        self.assertEqual(entry["args"][-1], hashlib.sha256(request.read_bytes()).hexdigest())
        return json.loads(request.read_text("utf-8")), {
            call.args[1]["path"] for call in check.call_args_list
        }

    def test_256_targets_and_detector_environments(self):
        self.pair(256)
        detector = self.root / "detector-python"
        detector.touch()
        overlay = self.root / "overlay.py"
        overlay.touch()
        self.args.detector_python_for = [f"multidomain={detector}"]
        self.args.detector_overlay_for = [f"mci_road={overlay}"]
        request, weights = self.approved()
        self.assertEqual({t["task_id"]: t["services"] for t in request["targets"]}, {
            "T02": ["domain_review", "mci_road"],
            "T03": ["domain_review", "multidomain", "changeformer_dsifn"],
            "T05": ["domain_review", "forest_change"],
        })
        self.assertEqual(len(weights), 4)
        detectors = request["services"]
        self.assertEqual(detectors["multidomain"]["command"], str(detector))
        self.assertEqual(detectors["mci_road"]["command"], sys.executable)
        self.assertEqual(detectors["mci_road"]["args"], [
            "-I", "-B", "-S", "-X", "utf8", str(overlay), "mci_road",
        ])
        self.assertEqual(detectors["domain_review"]["env"]["RS_CHECKPOINT_ROOT"], str(self.root))

    def test_512_targets_share_bifa_with_both_weights_checked(self):
        self.pair(512)
        request, weights = self.approved()
        self.assertEqual({t["task_id"]: t["services"] for t in request["targets"]}, {
            "T03": ["domain_review", "multidomain"],
            "T04": ["domain_review", "mambascd_second"],
            "T06": ["domain_review", "multidomain"],
        })
        self.assertEqual({Path(path).name for path in weights if "bifa" in path},
                         {"DSIFN.pth", "CLCD.pth"})

    def test_explicit_legacy_task_checks_only_its_weights(self):
        self.pair(512)
        self.args.task_id = "T06"
        request, weights = self.approved()
        self.assertEqual([t["task_id"] for t in request["targets"]], ["T06"])
        self.assertEqual({Path(path).name for path in weights}, {"CLCD.pth"})

    def test_explicit_incompatible_task_fails(self):
        self.pair(256)
        self.args.task_id = "T06"
        with self.assertRaisesRegex(ValueError, "compatible pair"):
            bind(self.args)

    def test_missing_shared_checkpoint_only_excludes_its_own_task(self):
        self.pair(512)

        def check(root, record):
            if record["path"].endswith("CLCD.pth"):
                raise ValueError("missing")
            return root / record["path"]

        with patch("bind.checked_weight", side_effect=check):
            approved = bind(self.args).parent / "approved.json"
            self.assertEqual({t["task_id"] for t in json.loads(approved.read_text())["targets"]},
                             {"T03", "T04"})
            self.args.task_id = "T06"
            with self.assertRaisesRegex(ValueError, "missing"):
                bind(self.args)
