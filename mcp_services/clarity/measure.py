"""Measure native image sharpness with the published scikit-image blur metric."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.measure import blur_effect


def measure_tile(path: Path) -> dict:
    data = path.read_bytes()
    with Image.open(BytesIO(data)) as image:
        if image.mode != "RGB" or image.size != (256, 256):
            raise ValueError("Expected a native 256 by 256 RGB tile")
        gray = np.asarray(image.convert("L"))
    cuts = np.percentile(gray, (1, 99))
    quadrants = []
    for y in (0, 128):
        for x in (0, 128):
            patch = gray[y:y + 128, x:x + 128]
            with np.errstate(divide="ignore", invalid="ignore"):
                blur = float(blur_effect(patch, h_size=11))
            quadrants.append(dict(x=x, y=y, blur=blur if np.isfinite(blur) else None))
    with np.errstate(divide="ignore", invalid="ignore"):
        global_blur = float(blur_effect(gray, h_size=11))
    span = float(cuts[1] - cuts[0])
    supported = span >= 16 and all(q["blur"] is not None and q["blur"] < 0.35 for q in quadrants)
    return dict(path=str(path), sha256=sha256(data).hexdigest(), p01_p99_span=span,
                quadrants=quadrants, global_blur=global_blur if np.isfinite(global_blur) else None,
                supports_native_detail=supported)
