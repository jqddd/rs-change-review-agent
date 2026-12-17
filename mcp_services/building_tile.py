"""Read an opaque, fully valid native 8-bit RGB tile for specialist inference."""
from pathlib import Path

import numpy as np
from PIL import Image

from algorithms.registered_coverage import require_full_registration_coverage


def read_rgb_tile(filename):
    path = Path(filename)
    if not path.is_absolute():
        raise ValueError("Expected an absolute path to a local image")
    with path.open("rb") as stream, Image.open(stream) as image:
        if (image.format not in {"PNG", "JPEG"} or image.mode != "RGB" or image.size != (256, 256)
                or "transparency" in image.info or any("nodata" in key.lower().replace("_", "") for key in image.info)):
            raise ValueError("Expected a fully valid, opaque RGB 256x256 PNG/JPEG")
        require_full_registration_coverage(path, image)
        if image.format == "PNG":
            offset = stream.tell()
            stream.seek(24)  # PNG IHDR bit depth and color type, before Pillow's RGB conversion.
            depth_and_type = stream.read(2)
            stream.seek(offset)
            if depth_and_type != bytes((8, 2)):
                raise ValueError("Expected native 8-bit RGB PNG")
        elif getattr(image, "bits", None) != 8:
            raise ValueError("Expected native 8-bit RGB JPEG")
        return np.asarray(image, dtype=np.float32)
