"""Experimental 512px evidence around a native 256px target. Never authorize from context alone."""
from __future__ import annotations

from math import hypot
import cv2
import numpy as np
from .structural import gray, _structure, _match_pair, _local_conflict
from .landmarks import _repeating
from .motion import apply_translation, correction_offset


def _summary(records):
    """Dominant supported translation, with the full set retained for conflict checking."""
    if not records:
        return dict(count=0)
    z=np.array(records,dtype=float)
    offsets=z[:,2:4]
    # Select a spatially repeated mode before taking its robust centre.
    d=np.sum((offsets[:,None,:]-offsets[None,:,:])**2,axis=-1)
    mode=(d<=1.5**2).sum(1).argmax()
    point=np.median(offsets[d[mode]<=1.5**2],axis=0)
    dist=np.linalg.norm(offsets-point,axis=1)
    inliers=dist<=1.6
    xy=z[inliers,:2]
    if not len(xy):
        return dict(count=0)
    span=float(np.linalg.norm(xy[:,None,:]-xy[None,:,:],axis=2).max())
    strong=(z[:,4]>=.38)&(z[:,5]>=.09)
    out=dist>2.4
    return dict(count=len(z),n=int(inliers.sum()),fraction=float(inliers.mean()),span=span,
                d=point.tolist(),diameter=float(np.median(dist[inliers])),
                strong_out=int((strong & out).sum()),other=int(out.sum()),
                min_score=float(np.min(z[inliers,4])))


def context_measure(first, second, x, y):
    if (first.shape!=(512,512,3) or first.dtype!=np.uint8 or second.shape!=first.shape
            or second.dtype!=np.uint8 or type(x)!=int or type(y)!=int or not 0<=x<=256 or not 0<=y<=256):
        raise ValueError("Two complete 512-pixel frames and an interior target are required")
    a,b=gray(first),gray(second)
    target_a,target_b=[im[y:y+256,x:x+256]for im in (a,b)]
    if _repeating(target_a) or _repeating(target_b):
        return dict(periodic=True,inner=dict(count=0),outer=dict(count=0))
    src,dst=(_structure(im,gradients=False) for im in (a,b))
    inner,outer=[],[]
    # The search extends by 12px. No support cell straddles the target boundary.
    radius=28
    margin=radius+12
    for v in range(48,465,32):
        for u in range(48,465,32):
            inside=(x+margin<=u<=x+256-margin and y+margin<=v<=y+256-margin)
            outside=(u<=x-margin or v<=y-margin or u>=x+256+margin or v>=y+256+margin)
            if not inside and not outside:
                continue
            m=_match_pair(src,dst,u,v,patch_radius=radius)
            if (not m or m["psr"]<3 or m["ncc"]<.15 or m["prominence"]<.035 or
                    m["roundtrip"]>.8 or hypot(m["dx"],m["dy"])>12):
                continue
            dest=inner if inside else outer
            dest.append([u,v,m["dx"],m["dy"],m["ncc"],m["prominence"]])
    return dict(periodic=False,inner=_summary(inner),outer=_summary(outer))


def candidate(m, contextual, *, min_inner=2, min_outer=6, center_fraction=.65, outer_fraction=.55,
              max_gap=1.25, min_translation=3.0):
    """An additional review only. Irreconcilable evidence is never resolved by the larger field."""
    if m["periodic"]:
        return "periodic",None
    inner,outer=m["inner"],m["outer"]
    if not inner["count"] or inner["n"]<min_inner or inner["span"]<80:
        return "weak_center",None
    if inner["fraction"]<center_fraction or inner["strong_out"]:
        return "center_disagreement",None
    dx,dy=inner["d"]
    if contextual:
        if (not outer["count"] or outer["n"]<min_outer or outer["span"]<180
                or outer["fraction"]<outer_fraction):
            return "weak_surroundings",None
        if hypot(dx-outer["d"][0],dy-outer["d"][1])>max_gap:
            return "center_ring_disagreement",None
    length=hypot(dx,dy)
    if length<=1.5:
        return "possible_identity",[0,0]
    if min_translation<=length<=11.5:
        return "possible_translation",correction_offset(dx,dy)
    return "ambiguous_movement",None


def localized(first, second):
    """Use a denser field for small residuals after identity or resampling."""
    a,b=gray(first),gray(second)
    # A complementary high-pass check for small texture patches under illumination changes.
    src,dst=(_structure(im,gradients=False) for im in (a,b))
    votes=[]
    for y in range(14,245,12):
        for x in range(14,245,12):
            r=_match_pair(src,dst,x,y,patch_radius=12)
            if (r is None or r["ncc"]<.52 or r["prominence"]<.12 or r["psr"]<3.5
                    or r["roundtrip"]>.55 or hypot(r["dx"],r["dy"])<=2.25):
                continue
            dx,dy=r["dx"],r["dy"]
            if r["ncc"]>=.88 and r["prominence"]>=.20:
                return "isolated_motion"
            if any(hypot(dx-u,dy-v)<=1.1 and hypot(x-p,y-q)<=40 for p,q,u,v in votes):
                return "coherent_motion"
            votes.append((x,y,dx,dy))
    if _local_conflict(a,b):
        return "small_patch_motion"
    return None


def postcheck(a,b,x,y,offset):
    target=apply_translation(b,x,y,offset)
    if target is None:
        return dict(usable=False,reason="missing_border")
    contradiction=localized(a[y:y+256,x:x+256],target)
    return dict(usable=contradiction is None,reason=contradiction or "review_only")
