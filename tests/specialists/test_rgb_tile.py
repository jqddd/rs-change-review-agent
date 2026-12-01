from pathlib import Path
import struct
import tempfile
import unittest
import zlib

import numpy as np
from PIL import Image

from mcp_services.building_tile import read_rgb_tile


class NativeTileTests(unittest.TestCase):
    def test_native_rgb_and_partial_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "aligned.png"
            Image.new("RGB", (256, 256), (10, 20, 30)).save(path)
            np.testing.assert_array_equal(read_rgb_tile(str(path))[0, 0], [10, 20, 30])
            Image.new("L", (256, 256), 0).save(path.with_name("valid.png"))
            with self.assertRaisesRegex(ValueError, "coverage"):
                read_rgb_tile(str(path))

    def test_pillow_rgb_mode_does_not_imply_eight_bit_samples(self):
        def chunk(tag, payload):
            return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sixteen.png"
            header = struct.pack(">IIBBBBB", 256, 256, 16, 2, 0, 0, 0)
            data = zlib.compress(bytes((1 + 256 * 6) * 256))
            path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                             + chunk(b"IDAT", data) + chunk(b"IEND", b""))
            with self.assertRaisesRegex(ValueError, "native 8-bit"):
                read_rgb_tile(str(path))
