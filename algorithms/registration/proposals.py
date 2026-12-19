"""Bounded native-grid motion candidates. This stage alone never approves alignment."""
from __future__ import annotations

from math import ceil, hypot, isfinite
from .motion import correction_offset


def measurement(method, r):
    if not r.get("valid", True):
        return None
    if method not in ("phase", "ecc", "sift", "ncc", "xfeat", "xfeat_star", "loftr"):
        raise ValueError(method)
    dx, dy = r["dx"], r["dy"]
    if not all(type(v) in (int, float) and isfinite(v) for v in (dx,dy)) or hypot(dx,dy) > 12:
        return None
    return [dx, dy]


def proposal(method, r):
    """A comparison arm with a density-adjusted veto followed by independent local checks.

    A second veto applies to the warped pixels. High match counts cannot substitute for
    spatial coverage or an acceptable geometric fit.
    """
    d = measurement(method, r)
    if d is None:
        return None
    if method in ("phase","ecc"):
        if r["action"] not in ("direct","correct"):
            return None
    else:
        if not all(type(r[k]) in (int,float) and isfinite(r[k]) for k in (
                "inliers","ratio","unique","quadrants","hull","median","drift","local_votes")):
            return None
        if not (r["inliers"] >= 6 and r["unique"] >= r["inliers"] and 0 <= r["ratio"] <= 1 and
                3 <= r["quadrants"] <= 4 and .12 <= r["hull"] <= 1 and 0 <= r["median"] <= 1.35):
            return None
        if r["ratio"] < .4 and not (r["inliers"] >= 32 and r["ratio"] >= .15):
            return None
        if not (0 <= r["drift"] <= 1.5 and 0 <= r["local_votes"] < max(3, ceil(.03*r["unique"]))):
            return None
    return [0,0] if hypot(*d) <= 1 else correction_offset(*d)
