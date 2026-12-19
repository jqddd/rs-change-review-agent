"""Additional image measurements for estimates only, never a registration certificate."""

from __future__ import annotations

import cv2
import numpy as np

from .landmarks import _repeating
from .structural import _check, _local_conflict, _match_pair, _structure


def estimate_grid(a: np.ndarray, b: np.ndarray) -> dict:
    """Check a native target using two detail scales at each fixed centre.

    Use only real pixels. Both searches include the entire +/-12 pixel range
    before rejecting edge peaks. The host decides whether estimates are allowed.
    """
    _check(a, b)
    result = dict(
        method="reciprocal_grid_v2",
        periodic=bool(_repeating(a) or _repeating(b)),
        matches=[],
        local_motion=[],
    )
    if result["periodic"]:
        return result
    for scale in (0, 1):
        planes = (a, b) if scale == 0 else (cv2.GaussianBlur(im, (0, 0), 1.75) for im in (a, b))
        src, dst = (_structure(im, gradients=False) for im in planes)
        for y in range(48, 209, 40):
            for x in range(48, 209, 40):
                m = _match_pair(src, dst, x, y, patch_radius=36)
                if (
                    m
                    and m["psr"] >= 3
                    and m["ncc"] >= 0.15
                    and m["prominence"] >= 0.035
                    and m["roundtrip"] <= 0.8
                ):
                    result["matches"].append(dict(scale=scale, **m))
    # This independent veto is also used by the strict rigid verifier.
    result["local_motion"] = _local_conflict(a, b) or []
    return result
