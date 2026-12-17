"""Anonymous RGB pair descriptors for offline experiments 2–4."""

from collections.abc import Iterable

import cv2
import numpy as np
from skimage.feature import local_binary_pattern


FEATURE_VERSION = "rgb16-lbp2-hellinger-v1"
_COLOR_BINS = 16
_TEXTURE_MAX_SIDE = 256
_LBP_SCALES = ((8, 1), (16, 2))
_COMPONENTS = {
    "color": (("red", _COLOR_BINS), ("green", _COLOR_BINS), ("blue", _COLOR_BINS)),
    "texture": (("lbp_r1", 10), ("lbp_r2", 18)),
}


def _distribution(counts: np.ndarray) -> np.ndarray:
    return counts.astype(np.float64) / counts.sum(dtype=np.float64)


def _describe(rgb: np.ndarray) -> dict[str, np.ndarray]:
    color = [
        _distribution(cv2.calcHist([rgb], [channel], None, [_COLOR_BINS], [0, 256]).ravel())
        for channel in range(3)
    ]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    longest = max(height, width)
    if longest > _TEXTURE_MAX_SIDE:
        ratio = _TEXTURE_MAX_SIDE / longest
        size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)

    texture = []
    for points, radius in _LBP_SCALES:
        # Replicate edge pixels so even one-pixel crops have defined neighborhoods.
        padded = np.pad(gray, radius, mode="edge")
        codes = local_binary_pattern(padded, points, radius, method="uniform")
        valid_codes = codes[radius:-radius, radius:-radius].astype(np.intp)
        texture.append(_distribution(np.bincount(valid_codes.ravel(), minlength=points + 2)))
    return {"color": np.concatenate(color), "texture": np.concatenate(texture)}


def features(before: np.ndarray, after: np.ndarray) -> dict[str, np.ndarray]:
    """Average the two dates' per-image distributions with equal weight."""
    for rgb in (before, after):
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.dtype != np.uint8
            or rgb.ndim != 3
            or rgb.shape[2] != 3
            or not rgb.size
        ):
            raise ValueError("Each phase must be a nonempty H×W×3 RGB uint8 array")
    if before.shape != after.shape:
        raise ValueError("Phase shapes must match the same target window")
    first, second = _describe(before), _describe(after)
    return {name: (first[name] + second[name]) / 2 for name in _COMPONENTS}


def _component_distances(name: str, left: np.ndarray, right: np.ndarray) -> dict[str, float]:
    delta = (np.sqrt(left) - np.sqrt(right)) ** 2
    parts = {}
    offset = 0
    for label, bins in _COMPONENTS[name]:
        parts[label] = float(np.sqrt(delta[offset:offset + bins].sum() / 2))
        offset += bins
    return parts


def _average(parts: dict[str, float]) -> float:
    return sum(parts.values()) / len(parts)


def fit(reference_features: Iterable[dict[str, np.ndarray]]) -> dict[str, float]:
    """Fit each joint scale to the median distance from its reference centroid."""
    references = list(reference_features)
    if not references:
        raise ValueError("At least one reference pair is required")
    fitted = {}
    for name in _COMPONENTS:
        vectors = [row[name] for row in references]
        center = np.mean(vectors, axis=0)
        offsets = [_average(_component_distances(name, row, center)) for row in vectors]
        spread = float(np.median(offsets))
        # A constant or near-constant reference library has no reliable spread.
        fitted[name] = spread if spread > 1e-6 else 1.0
    return fitted


def distances(
    query: dict[str, np.ndarray], reference: dict[str, np.ndarray], fitted: dict[str, float]
) -> dict[str, dict]:
    """Return per-reference distances, with smaller values indicating greater similarity."""
    color = _component_distances("color", query["color"], reference["color"])
    texture = _component_distances("texture", query["texture"], reference["texture"])
    color_distance, texture_distance = _average(color), _average(texture)
    scaled = {"color": color_distance / fitted["color"], "texture": texture_distance / fitted["texture"]}
    return {
        "exp2": {"distance": color_distance, "components": color},
        "exp3": {"distance": texture_distance, "components": texture},
        "exp4": {"distance": _average(scaled), "components": scaled},
    }
