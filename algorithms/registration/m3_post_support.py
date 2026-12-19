"""Local geometric support for private candidate review, not an admission policy.

0 means no conclusive local support. 1 means nearby background is mutually
consistent with a small displacement. 2 signals evidence for a larger displacement.
None of these values certifies an individual change or a registration.
"""
from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np

from .m3_post_evidence import _check
from .m3_post_followup import review_layers


@dataclass(frozen=True)
class SupportMap:
    status: np.ndarray
    unobserved: np.ndarray
    background_near: np.ndarray
    suspected_motion: np.ndarray
    flip_disagreement: np.ndarray
    new_motion: np.ndarray

    def summarize(self, mask):
        if (not isinstance(mask, np.ndarray) or mask.shape != self.status.shape
                or mask.dtype != np.uint8 or not np.isin(mask, (0, 1)).all()):
            raise ValueError("Expected a native binary candidate")
        result = {}
        for name in ("unobserved", "background_near", "suspected_motion", "flip_disagreement", "new_motion"):
            z = getattr(self, name)
            result[name] = int(z.sum())
            result["candidate_"+name] = int((mask & z).sum())
        return result


def _points(pts):
    # Count each 4px cell on either image only once. Do not choose points by closeness to zero.
    if (not isinstance(pts, np.ndarray) or pts.ndim != 2 or pts.shape[1] != 4
            or not np.isfinite(pts).all() or np.any((pts < 0) | (pts >= 256))):
        raise ValueError("Invalid local correspondences")
    unique = []
    used_a, used_b = set(), set()
    for i, (x, y, u, v) in enumerate(pts.astype(np.int32)//4):
        if (x,y) not in used_a and (u,v) not in used_b:
            used_a.add((x,y))
            used_b.add((u,v))
            unique.append(i)
    return pts[unique].astype(np.float32)


def _nearby(pts, excluded):
    """Vote only where the matcher has local support. No whole-window extrapolation."""
    near, far, uncertain = (np.zeros_like(excluded) for _ in range(3))
    if len(pts) < 4:
        return near, far
    xy = pts[:, :2]
    delta = pts[:, 2:] - xy
    x, y, u, v = pts.astype(np.int32).T
    outside = (excluded[y, x] | excluded[v, u]) == 0
    # Evidence of motion may exist *inside* a proposal. Positive support for a
    # small displacement comes only from separate background landmarks.
    for j, (px, py) in enumerate(xy):
        d = hypot(*delta[j])
        close = np.flatnonzero(((xy - xy[j])**2).sum(1) <= 24**2)
        agree = close[((delta[close] - delta[j])**2).sum(1) <= 1.5**2]
        center = (int(px), int(py))
        if (4 <= d <= 16 and len(agree) >= 4 and len(agree) >= .5 * len(close)
                and min(np.ptp(xy[agree], axis=0)) >= 8):
            cv2.circle(far, center, 16, 1, -1)
        if not outside[j]:
            continue
        if d > 2:
            if len(agree) >= 3 and d <= 16:
                cv2.circle(uncertain, center, 16, 1, -1)
            continue
        valid = agree[outside[agree] & ((delta[agree]**2).sum(1) <= 4)]
        if (len(valid) >= 6 and len(valid) >= .75 * int(outside[close].sum())
                and min(np.ptp(xy[valid], axis=0)) >= 8):
            cv2.circle(near, center, 24, 1, -1)
    return near & (1-uncertain), far


def support_map(a, b, mask, flip, post, locations, matches, *, layers=None):
    """Attach an independent correspondence check without altering prior layers or choices."""
    _check(a, b, mask, flip)
    if layers is None:
        layers = review_layers(a, b, mask, flip, post, locations)
    if not np.array_equal(layers.disagreement, mask ^ flip):
        raise ValueError("Different candidate views")
    exclusion = cv2.dilate(mask | flip, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    context, extra = _nearby(_points(matches), exclusion)
    risk = extra | layers.motion
    near = context & (1-risk)
    unknown = 1 - (risk | near)
    return SupportMap(near + 2*risk, unknown, near, risk, layers.disagreement,
                      extra & (1-layers.motion))
