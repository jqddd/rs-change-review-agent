"""Explicit coordinates and image dimensions at the local matcher boundary."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_framework.target_matcher import estimate, load_inputs


class TargetMatcherInputTest(unittest.TestCase):
    def test_dense_tiles_keep_their_nonzero_parent_coordinates(self):
        from PIL import Image

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tile, extent, incompatible = (root / name for name in ("tile.png", "parent.png", "rgba.png"))
            Image.new("RGB", (256, 256)).save(tile)
            Image.new("RGB", (512, 512)).save(extent)
            Image.new("RGBA", (256, 256)).save(incompatible)
            for method in ("minima", "roma"):
                with self.subTest(method=method):
                    target = [768, 1, 256, 256]
                    arrays = load_inputs(method, [tile, tile], target)
                    self.assertEqual([array.shape for array in arrays], [(256, 256, 3)] * 2)
                    with patch("agent_framework.target_matcher.load") as load:
                        with self.assertRaisesRegex(ValueError, "native_256_square_tiles"):
                            estimate(method, [tile, extent], target, root)
                        with self.assertRaisesRegex(ValueError, "uint8_RGB"):
                            estimate(method, [tile, incompatible], target, root)
                        load.assert_not_called()

    def test_hai_requires_matching_native_parents_and_an_in_bounds_target(self):
        from PIL import Image

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tile, half, full = (root / name for name in ("tile.png", "half.png", "full.png"))
            for path, size in ((tile, 256), (half, 512), (full, 1024)):
                Image.new("RGB", (size, size)).save(path)
            for path, edge in ((half, 512), (full, 1024)):
                target = [edge - 256, 1, 256, 256]
                arrays = load_inputs("hai", [path, path], target)
                self.assertEqual([array.shape for array in arrays], [(edge, edge, 3)] * 2)
            with self.assertRaisesRegex(ValueError, "native_512_or_1024_square_parent"):
                load_inputs("hai", [tile, tile], [0, 0, 256, 256])
            with self.assertRaisesRegex(ValueError, "matching_parent_dimensions"):
                load_inputs("hai", [half, full], [0, 0, 256, 256])
            with self.assertRaisesRegex(ValueError, "target_outside_native_parent"):
                load_inputs("hai", [half, half], [257, 1, 256, 256])
