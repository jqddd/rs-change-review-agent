"""Regression tests for native position probes, stability gates and evidence integrity."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agent_framework import position_review as review
from agent_framework.review_handoff import digest
from mcp_services.native_grid.native_grid import pixels_sha256, read_rgb


class PositionReviewTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.output = self.directory / "run"
        self.parents = {}
        self.inputs = {}
        self.source = {"source": {"dataset": "fotbcd"}, "window": [0, 0, 256, 256],
                       "parents": {}, "parent_sha256": {}, "pixel_sha256": {},
                       "native_product": {"registration_bound_px": None}}
        rng = np.random.default_rng(42)
        for side in ("before", "after"):
            image = rng.integers(0, 256, (300, 300, 3), dtype=np.uint8)
            parent = self.directory / (side + "_parent.png")
            tile = self.directory / (side + ".png")
            with rasterio.open(parent, "w", driver="PNG", width=300, height=300, count=3, dtype="uint8") as ds:
                ds.write(image.transpose(2, 0, 1))
            crop = image[:256, :256]
            review.write_png(tile, crop)
            self.parents[side] = image
            self.inputs[side] = dict(path=str(tile), sha256=digest(tile))
            self.source["parents"][side] = str(parent)
            self.source["parent_sha256"][side] = digest(parent)
            self.source["pixel_sha256"][side] = pixels_sha256(crop)
        self.measured = [dict(dx=2, dy=1, x=120, y=100)]
        self.initial = np.zeros((256, 256), dtype="uint8")
        self.initial[180:193, 175:197] = 1

    def prepare(self, measured=None):
        return review.PositionReview("fotbcd", self.source, self.inputs,
                                     self.measured if measured is None else measured, self.output)

    def prediction(self, probe, replace=None):
        folder = self.output / "fixture_predictions"
        folder.mkdir(exist_ok=True)
        masks = []
        original = self.initial
        for i, pair in enumerate(probe.pairs):
            ax, ay = probe.views[i-1]["before_origin"] if i else (0, 0)
            predicted = np.zeros_like(original)
            predicted[:256-ay, :256-ax] = original[ay:, ax:]
            if replace and replace[0] == i:
                predicted = replace[1]
            path = folder / f"view_{i:02d}.png"
            review.write_png(path, predicted)
            masks.append(dict(mask_path=str(path), sha256=digest(path),
                              input_sha256={side: info["sha256"] for side, info in pair.items()}))
        return dict(checkpoint_sha256=probe.checkpoint, masks=masks)

    def test_real_parent_crops_and_edge_coverage_are_recorded(self):
        probe = self.prepare()
        self.assertEqual(len(probe.views), 10)
        for view, pair in zip(probe.views, probe.pairs[1:], strict=True):
            for side, info in pair.items():
                x, y = view[side + "_origin"]
                expected = self.parents[side][y:y+256, x:x+256]
                self.assertTrue(np.array_equal(read_rgb(Path(info["path"]).read_bytes()), expected))
        result = probe.observe(self.prediction(probe))
        self.assertTrue(result["accepted"])
        uncertainty = review.read_mask(result["uncertainty"], result["sha256"])
        self.assertTrue(uncertainty[:4, :].all())
        self.assertTrue(uncertainty[:, :4].all())
        self.assertTrue(uncertainty[96:120, 116:140].all())
        self.assertEqual(result["stable_foreground_share"], 1)

    def test_a_stable_full_window_cannot_override_unstable_foreground(self):
        probe = self.prepare()
        result = probe.observe(self.prediction(probe, (2, np.zeros_like(self.initial))))
        self.assertGreater(result["stable_share"], .90)
        self.assertEqual(result["stable_foreground_share"], 0)
        self.assertFalse(result["accepted"])

    def test_exact_or_oversize_shifts_stop_before_model_calls(self):
        for measured in ([dict(dx=2, dy=0, exact=True)], [dict(dx=8, dy=1)], [dict(dx=0, dy=float("nan"))]):
            with self.subTest(measured=measured), self.assertRaisesRegex(ValueError, "实测位移"):
                self.prepare(measured)
        self.assertFalse(self.output.exists())

    def test_second_ring_preserves_first_ring_and_requires_joint_stability(self):
        probe = self.prepare([dict(dx=-6, dy=-2)])
        self.assertEqual(probe.tested_rings, [4, 7])
        required = set(review.circle_offsets(4) + review.circle_offsets(7) + [(-6, -2), (0, 0)])
        self.assertEqual({tuple(view["offset"]) for view in probe.views}, required)
        self.assertEqual(len(probe.pairs), len(required) + 1)
        self.assertTrue(probe.observe(self.prediction(probe))["accepted"])
        outer = next(i for i, view in enumerate(probe.views, 1) if view["offset"] == [7, 0])
        self.assertFalse(probe.observe(self.prediction(probe, (outer, np.zeros_like(self.initial))))["accepted"])

    def test_declared_product_bound_prevents_extension(self):
        self.source["native_product"] = dict(registration_bound_px=4, registration_bound_relation="strictly_less_than")
        for shift in (4, 5):
            with self.subTest(shift=shift), self.assertRaisesRegex(ValueError, "刊发产品的位移界限"):
                self.prepare([dict(dx=shift, dy=0)])

    def test_zero_repeat_and_duplicate_file_are_verified(self):
        probe = self.prepare()
        bad_repeat = self.prediction(probe, (1, np.zeros_like(self.initial)))
        with self.assertRaisesRegex(ValueError, "零位移"):
            probe.observe(bad_repeat)
        duplicate = self.prediction(probe)
        duplicate["masks"][1] = duplicate["masks"][0]
        with self.assertRaisesRegex(ValueError, "重复文件"):
            probe.observe(duplicate)

    def test_parent_or_view_tampering_cannot_be_published(self):
        probe = self.prepare()
        returned = self.prediction(probe)
        view = returned["masks"][2]
        Path(view["mask_path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "文件与已核验指纹不一致"):
            probe.observe(returned)
        Path(self.source["parents"]["before"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "文件与已核验指纹不一致"):
            self.prepare()

    def test_untrusted_checkpoint_and_outside_mask_are_rejected(self):
        probe = self.prepare()
        returned = self.prediction(probe)
        with self.assertRaisesRegex(ValueError, "检查点"):
            probe.observe(dict(returned, checkpoint_sha256="0"*64))
        outside = self.directory / "outside.png"
        outside.write_bytes(Path(returned["masks"][0]["mask_path"]).read_bytes())
        returned["masks"][0]["mask_path"] = str(outside)
        with self.assertRaisesRegex(ValueError, "非本轮输出路径"):
            probe.observe(returned)


if __name__ == "__main__":
    unittest.main()
