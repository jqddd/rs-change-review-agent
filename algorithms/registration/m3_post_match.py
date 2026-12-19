"""Independent, local support measurements for an unresolved M3 candidate.

The matcher receives unedited images. Exclude endpoints near either proposal prior
to fitting the background. Do not filter away measured motion or certify a pair.
"""
from __future__ import annotations

from math import hypot

import cv2
import numpy as np

from .m3_post_evidence import _check
from .motion import fit_points


def outside_fit(a,b,mask,flip,matcher):
    _check(a,b,mask,flip)
    pts=matcher(a,b)
    if (not isinstance(pts,np.ndarray) or pts.ndim!=2 or pts.shape[1]!=4 or
        not np.isfinite(pts).all() or np.any((pts<0)|(pts>=256))):
        raise ValueError("Invalid match endpoints")
    # Both endpoints in the same native frame must be away from both proposals.
    avoid=cv2.dilate(mask|flip,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
    x,y,u,v=pts.astype(np.int32).T
    accepted=pts[(avoid[y,x]|avoid[v,u])==0]
    fit=fit_points(accepted)
    result=dict(all_matches=len(pts),background=fit)
    if fit["valid"]:
        result.update(center_distance=hypot(fit["dx"],fit["dy"]),
                      spatial_support=bool(fit["ratio"]>=.4 and fit["quadrants"]>=3 and
                                           fit["hull"]>=.12 and fit["median"]<=1.35),
                      deformation_warning=bool(fit["drift"]>1.5 or fit["local_votes"]>=3))
    return result
