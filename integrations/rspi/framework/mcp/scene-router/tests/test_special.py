"""Cross-check deployment examples against service and weight contracts."""
import csv
import json
from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parents[1]


class SpecialTests(unittest.TestCase):
    def test_relocated_profiles(self):
        sys.path.insert(0, str(HERE))
        try:
            from special import refresh_profiles
        finally:
            sys.path.pop(0)
        source = Path(os.environ["SCENE_SOURCE_ROOT"])
        models = json.loads((source / "configs/registry/models.json").read_bytes())
        profiles = {models[k]["tool_id"]: {"algorithm": name}
                    for k, name in (("R052", "floodvit"), ("R056", "worldfloods"))}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            weight = root / models["R052"]["checkpoint_files"][0]["path"]
            weight.parent.mkdir(parents=True)
            weight.touch()
            refresh_profiles(profiles, source, root, ("floodvit", "worldfloods"))
            self.assertTrue(profiles[models["R052"]["tool_id"]]["weights_present"])
            self.assertFalse(profiles[models["R056"]["tool_id"]]["weights_present"])
            refresh_profiles(profiles, source, root, ())
            self.assertFalse(profiles[models["R052"]["tool_id"]]["weights_present"])


    def test_special_bindings(self):
        for name, service, profile in (
            ("T03-irmad", "multidomain", "light"),
            ("T06-irmad", "multidomain", "light"),
            ("T15-irmad", "multidomain", "light"),
            ("T17-c2c", "multidomain", "light"),
            ("T06-dynamicworld", "dynamicworld_transition", None),
            ("T08-floodvit", "multidomain", None),
            ("T08-worldfloods", "multidomain", None),
            ("T09-prithvi", "prithvi_burn", None),
        ):
            with self.subTest(name=name):
                path = HERE / "templates" / (name + ".example.json")
                config = json.loads(path.read_bytes())
                target, = config["targets"]
                self.assertEqual(target["task_id"], name[:3])
                self.assertEqual(set(target["services"]), {"domain_review", service})
                args = config["services"][service]["args"]
                tail = ["<scene-router>/special.py", "<source>", "<weights>", service]
                if profile:
                    tail.append(profile)
                self.assertEqual(args[-len(tail):], tail)
                if name.startswith(("T08", "T09")):
                    selector = config["services"]["domain_review"]
                    self.assertEqual(selector["env"]["RS_CHECKPOINT_ROOT"], "<weights>")
                    self.assertIn("<source>/mcp_services/cross_scene/selector.py", selector["args"])

    def test_weight_placement(self):
        destinations = {}
        for line in (HERE / "weights/SHA256SUMS.txt").read_text("utf8").splitlines():
            digest, rel = line.split("  ", 1)
            destinations[rel] = digest
        with (HERE / "placement.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.reader(stream))[1:]
        self.assertEqual(len(rows), 22)
        self.assertEqual(len({row[2] for row in rows}), 22)
        self.assertTrue(all(row[2] == row[3] for row in rows))
        self.assertEqual(sum(row[1] == "R012" for row in rows), 2)
        self.assertNotIn("R057", {row[1] for row in rows})
        self.assertEqual({row[3]: row[5] for row in rows}, destinations)
