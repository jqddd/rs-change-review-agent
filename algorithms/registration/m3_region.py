"""Spatial support for screening only. No reprojection, alignment certificate or label input."""
from __future__ import annotations

import numpy as np

from .m3_screen import _structure


def _features(rgb):
    import cv2
    a = _structure(rgb)
    edge = cv2.magnitude(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1))
    return np.clip(a, -2., 2.), cv2.GaussianBlur(np.minimum(edge, 8.), (5, 5), 1.)


def _vote(surface):
    # Competing maxima within two pixels can belong to the same broad peak.
    y, x = np.unravel_index(surface.argmax(), surface.shape)
    yy, xx = np.ogrid[:25, :25]
    other = surface[(xx-x)**2+(yy-y)**2 > 9]
    score = float(surface[y, x])
    return dict(dx=int(x-12), dy=int(y-12), peak=round(score, 5),
                strength=round((score-float(other.mean())) / max(.0001, float(other.std())), 4),
                gap=round(score-float(other.max()), 5))


def region_votes(first, second):
    """Measure four same-grid quadrants and a joint correlation surface over ±12 native pixels."""
    import cv2
    if first.shape != (256, 256, 3) or second.shape != first.shape:
        raise ValueError("Only native RGB256 targets")
    a, b = _features(first), _features(second)
    surfaces = []
    for y in (0, 128):
        for x in (0, 128):
            joint = np.zeros((25, 25), dtype=np.float32)
            for weight, u, v in zip((.65, .35), a, b):
                patch = u[y+12:y+116, x+12:x+116]
                if patch.std() > .05:
                    joint += weight*cv2.matchTemplate(v[y:y+128, x:x+128], patch, cv2.TM_CCOEFF_NORMED)
            surfaces.append(joint)
    return dict(whole=_vote(np.mean(surfaces, axis=0)), quadrants=[_vote(s) for s in surfaces])
