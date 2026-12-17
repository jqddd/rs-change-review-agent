"""Call the matched single-window detector and bind its output to the original grid."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from algorithms.pair_grid.handoff import infer
from .building_backends import BACKENDS, prediction_path


def predict(manifest, destination, backend):
    data = json.loads(manifest.read_text(encoding="utf-8"))
    predictions = {}
    for tile in data["tiles"]:
        if tile["padded"] or tile["valid_pixels"] != 256 * 256:
            continue
        before, after = (str(manifest.parent / f"{tile['id']}_{side}.png") for side in ("A", "B"))
        result = yield BACKENDS[backend], {"image_before": before, "image_after": after}
        path = prediction_path(result)
        if not path:
            raise ValueError("Matched detector did not return a mask")
        with Image.open(Path(path)) as image:
            pixels = np.array(image)
        if pixels.shape != (256, 256) or not np.isin(pixels, (0, 1)).all():
            raise ValueError("Matched detector mask differs from its binary tile contract")
        predictions[before, after] = pixels
    infer(manifest, destination, lambda before, after: predictions[before, after])
    return {"predictions": str(destination), "coverage": str(destination / "coverage.json")}
