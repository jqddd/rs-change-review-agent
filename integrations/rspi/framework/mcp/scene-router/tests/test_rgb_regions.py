import hashlib
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgb_regions import count_regions


class RGBRegionTests(unittest.TestCase):
    def test_uses_verified_mask_and_existing_minimum_area(self):
        sys.path.insert(0, os.environ["SCENE_SOURCE_ROOT"])
        self.addCleanup(sys.path.pop, 0)
        with TemporaryDirectory() as folder:
            path = Path(folder).resolve() / "mask.png"
            image = Image.new("L", (256, 256))
            for i in range(6):
                image.putpixel((10 + i, 10 + i), 1)
            for i in range(5):
                image.putpixel((100, 50 + i), 1)
            image.save(path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(count_regions(path, digest, 65536, 11), 1)
            for counts in [(65535, 11), (65536, 10)]:
                with self.assertRaisesRegex(ValueError, "disagrees"):
                    count_regions(path, digest, *counts)
            image.putpixel((30, 30), 2)
            image.save(path)
            with self.assertRaisesRegex(ValueError, "Unverified"):
                count_regions(path, digest, 65536, 11)
            with self.assertRaisesRegex(ValueError, "disagrees"):
                count_regions(path, hashlib.sha256(path.read_bytes()).hexdigest(), 65536, 12)
