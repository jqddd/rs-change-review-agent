"""Recognize both generations of aligned.png + valid.png registration outputs."""
from pathlib import Path

from PIL import Image


def require_full_registration_coverage(path, image):
    if "scene_c_nodata_mask" in image.info:
        raise ValueError("Partially valid registration output; retain its valid.png and request review")
    path = Path(path)
    sibling = path.with_name("valid.png")
    if path.name.lower() == "aligned.png" and sibling.is_file():
        with Image.open(sibling) as valid:
            if valid.mode != "L" or valid.size != image.size or valid.getextrema() != (1, 1):
                raise ValueError("Registration valid.png does not establish full tile coverage")
