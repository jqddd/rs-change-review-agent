"""Find spatially repeated displacement within a small, highly similar region."""
from __future__ import annotations

import numpy as np
from .m3_screen import _structure


def _peak(a,b,x,y):
    import cv2
    template = a[y-9:y+9, x-9:x+9]
    if template.std() < .3:
        return None
    scores = cv2.matchTemplate(b[y-21:y+21,x-21:x+21],template,cv2.TM_CCOEFF_NORMED)
    _,v,_,(u,w) = cv2.minMaxLoc(scores)
    if v < .54 or v - scores[12,12] < .18:
        return None
    scores[max(0,w-2):w+3,max(0,u-2):u+3] = -1
    if v - scores.max() < .085:
        return None
    return u-12,w-12


def patch_motion(first,second):
    """Independent small-template check. A failed match is not a vote for alignment."""
    from .landmarks import _repeating
    from .structural import gray
    if first.shape != (256,256,3) or second.shape != first.shape:
        raise ValueError("Expected a native RGB256 target")
    a,b = _structure(first), _structure(second)
    periodic = bool(_repeating(gray(first)) or _repeating(gray(second)))
    # Include windows near the edge, but never invent pixels outside the shared grid.
    candidates = []
    for y in range(24,233,8):
        for x in range(24,233,8):
            peak = _peak(a,b,x,y)
            if peak is None:
                continue
            u,v = peak
            if u*u+v*v <= 9 or min(x+u,y+v)<21 or max(x+u,y+v)>235:
                continue
            back = _peak(b,a,x+u,y+v)
            if back is None or (back[0]+u)**2+(back[1]+v)**2>2:
                continue
            candidates.append((x,y,u,v))
    n, point = 0,None
    if candidates:
        m = np.asarray(candidates)
        for i, (x,y,u,v) in enumerate(candidates):
            delta = m-m[i]
            close = m[(np.sum(delta[:,:2]**2,axis=1)<=24**2)&(np.sum(delta[:,2:]**2,axis=1)<=2)]
            if len(close) > n and min(np.ptp(close[:,:2],axis=0)) >= 8:
                n, point = len(close), [x,y,u,v]
    return dict(patch_votes=n,patch_peak=point,periodic=periodic)
