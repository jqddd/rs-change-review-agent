import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np
import rasterio

from agent_framework.view_review import mask_pixels, protect_initial_foreground
from agent_framework.building_review import BuildingReview


class ViewSelectionTests(unittest.TestCase):
    def test_position_checked_mask_and_explicit_changed_candidate_stop_before_statistics(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "mask.png"
            path.write_bytes(b"position-checked mask")
            flow = BuildingReview.__new__(BuildingReview)
            flow.stop = Mock()
            flow.facts = {"position_review": {"initial": {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}}
            flow.contract = {"mask_policy": "adopt", "size": 16}
            steps = flow.finish_prediction(str(path), "fotbcd", {}, {}, None, "", {})
            self.assertEqual(next(steps)[0], "review_candidates")
            with self.assertRaises(StopIteration):
                steps.send({"decision": "m6.json", "candidates": {"remove_specks": {"removed": 1}}})
            flow.stop.assert_called_once()

    def test_mix_of_additions_and_removals_retains_initial_foreground(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            comparison = {"added": 1, "removed": 1}
            for key, column in (("initial", 10), ("candidate", 12)):
                path = root / (key + ".png")
                data = np.zeros((256, 256), dtype="uint8")
                data[10, column] = 1
                with rasterio.open(path, "w", driver="PNG", count=1, width=256, height=256, dtype="uint8") as frame:
                    frame.write(data, 1)
                comparison[key] = str(path)
                comparison[key + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            selected = protect_initial_foreground(comparison, root)
            pixels = mask_pixels(selected["path"])
            self.assertTrue(pixels[10, 10] and pixels[10, 12])
            self.assertEqual(int(pixels.sum()), 2)
            self.assertEqual(selected["removed"], 0)
            comparison["candidate_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                protect_initial_foreground(comparison, root)
