"""Local evidence after an optional native-grid translation, independent of the proposing matcher."""
from __future__ import annotations

from math import hypot
import cv2
import numpy as np

from .structural import _local_conflict, _check, gray
from .landmarks import _repeating
from .motion import support


def _peak(src, dst, x, y):
    width = 32
    patch = src[y:y+width, x:x+width]
    if patch.std() < 2.:
        return None
    left, top = max(x-12, 0), max(y-12, 0)
    window = dst[top:y+width+12, left:x+width+12]
    scores = cv2.matchTemplate(window, patch, cv2.TM_CCOEFF_NORMED)
    _, best, _, (u, v) = cv2.minMaxLoc(scores)
    if best < .55:
        return None
    dx, dy = left+u-x, top+v-y
    gain = best - float(scores[y-top, x-left])
    scores[max(0,v-2):v+3, max(0,u-2):u+3] = -2.
    margin = best - float(scores.max())
    if margin < .04:
        return None
    return dx, dy, best, margin, gain


def _blocks(a, b):
    # Small templates retain evidence that is discarded by a robust global fit.
    for y in range(4, 221, 24):
        for x in range(4, 221, 24):
            m = _peak(a,b,x,y)
            if not m:
                continue
            u, v = m[:2]
            n = _peak(b,a,x+u,y+v)
            if not n or n[:2] != (-u,-v):
                continue
            yield x+16, y+16, u, v, min(m[2],n[2]), min(m[3],n[3]), min(m[4],n[4])


def _cell_conflict(cells):
    outside = [(x,y,u,v) for x,y,u,v,corr,margin,gain in cells if
               hypot(u,v) > 2 and corr >= .70 and margin >= .06 and gain >= .10]
    for x,y,u,v in outside:
        for p,q,r,s in outside:
            if 20 <= hypot(x-p,y-q) <= 64 and hypot(u-r,v-s) <= 1.5:
                return [x,y,u,v]
    return None


def measure_residual(first, second):
    """Confirm identity over multiple areas and look for contradictory local evidence.

    No guessed pixels, padding, global labels, parent paths or dataset-specific thresholds.
    This checker is not an absolute registration certificate.
    """
    a, b = gray(first), gray(second)
    _check(a,b)
    if _repeating(a) or _repeating(b):
        return dict(conflict=True, reason="periodic_pattern")
    cells = list(_blocks(a,b))
    conflict = _cell_conflict(cells)
    if conflict:
        return dict(conflict=True, reason="regional_motion", local=conflict)
    close = [(x,y) for x,y,u,v,*_ in cells if hypot(u,v) <= 1.5]
    q, h = support(np.asarray(close)) if len(close) >= 3 else (0,0.)
    result = dict(conflict=False, cells=len(cells), near=len(close), quadrants=q, hull=h,
                  fraction=len(close)/max(1,len(cells)))
    if len(close) < 3:
        return dict(result, reason="insufficient_texture")
    # Retain the original 14px veto for small high-confidence residuals.
    evidence = _local_conflict(a,b)
    if evidence:
        p=evidence[0]
        return dict(result, conflict=True, reason="small_local_displacement",
                    local=[p["x"],p["y"],p["dx"],p["dy"]])
    return dict(result,reason="measured")
