"""A shared robust point-to-motion reducer for the M3 comparison."""
from __future__ import annotations

from math import hypot
import cv2
import numpy as np

CORNERS = np.array([[0.,0.],[255.,0.],[0.,255.],[255.,255.]], np.float64)
CENTER = np.array([127.5,127.5])


def support(p):
    hull=cv2.convexHull(np.ascontiguousarray(p,dtype=np.float32))
    q=np.unique((p[:,0]>=128)*2+(p[:,1]>=128)).size
    return int(q), float(cv2.contourArea(hull))/65536.


def fit_points(pairs):
    """An independent correspondence is required at each source and destination.

    Similarity is used to diagnose rotation/scale, never to enable projective warps.
    The true output channel is either a translation proposal or abstention.
    """
    data=np.asarray(pairs,dtype=np.float64)
    if data.ndim!=2 or data.shape[1]!=4 or not np.isfinite(data).all() or (
            data.size and (data.min()<0 or data.max()>=256)):
        raise ValueError("Invalid keypoint coordinates")
    # Keep one sample per distinct 1px cell, avoiding duplicate SIFT orientations.
    # No preference for small or zero shifts.
    used, targets, indices=set(),set(),[]
    for i,(x,y,u,v) in enumerate(data):
        a,b=(int(x),int(y)),(int(u),int(v))
        if a in used or b in targets:
            continue
        indices.append(i)
        used.add(a)
        targets.add(b)
    counts=dict(pairs=len(data),unique=len(indices))
    if len(indices)<6:
        return dict(**counts,valid=False,reason="too_few")
    src=np.ascontiguousarray(data[indices,:2])
    dst=np.ascontiguousarray(data[indices,2:])
    mat,good=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=2.1,
                                         maxIters=2000,confidence=.999,refineIters=15)
    if mat is None or not np.isfinite(mat).all() or good is None:
        return dict(**counts,valid=False,reason="no_consensus")
    mask=good.ravel().astype(bool)
    counts.update(inliers=int(mask.sum()),ratio=float(mask.mean()))
    if counts["inliers"]<6:
        return dict(**counts,valid=False,reason="too_few_inliers")
    a,b=src[mask],dst[mask]
    qa,ha=support(a)
    qb,hb=support(b)
    rot=mat[:,:2]
    shift=mat[:,2]
    center=rot@CENTER+shift-CENTER
    corners=CORNERS@rot.T+shift-CORNERS
    err=np.linalg.norm(a@rot.T+shift-b,axis=1)
    lengths=np.linalg.norm(corners,axis=1)
    drift=np.linalg.norm(corners-center,axis=1)
    # A second coherent region contradicting the main model is actionable
    # even when RANSAC has correctly fitted the dominant background.
    residual=dst-(src@rot.T+shift)
    outside=np.linalg.norm(residual,axis=1)>3
    local_votes=0
    if outside.sum()>=3:
        pts=src[outside]
        vectors=residual[outside]
        # Bound work on large outlier sets. Counts are a veto, not a precision claim.
        if len(pts)>384:
            pick=np.linspace(0,len(pts)-1,384,dtype=int)
            pts,vectors=pts[pick],vectors[pick]
        nearby=(pts[:,None,0]-pts[None,:,0])**2+(pts[:,None,1]-pts[None,:,1])**2
        dist=(vectors[:,None,0]-vectors[None,:,0])**2+(vectors[:,None,1]-vectors[None,:,1])**2
        local_votes=int(((nearby<=72**2)&(nearby>=8**2)&(dist<=1.5**2)).sum(axis=1).max())+1
    return dict(**counts,valid=True,dx=float(center[0]),dy=float(center[1]),hull=min(ha,hb),
                quadrants=min(qa,qb),median=float(np.median(err)),maximum=float(err.max()),
                rotation=float(np.degrees(np.arctan2(rot[1,0],rot[0,0]))),
                max_corner=float(lengths.max()),drift=float(drift.max()),local_votes=local_votes,
                inlier_max_step=float(np.linalg.norm(a-b,axis=1).max()))


def single(method, motion):
    """The fixed comparison gate. It does not attest to absolute alignment."""
    if not motion.get("valid",True):
        return "unknown"
    r=hypot(motion["dx"],motion["dy"])
    if method=="phase":
        if motion["response"]<.4:
            return "unknown"
    elif method=="ecc":
        p=motion["phase"]
        if motion["response"]<.7 or hypot(p["dx"]-motion["dx"],p["dy"]-motion["dy"])>1.5:
            return "unknown"
    else:
        if motion["ratio"]<.4 or motion["quadrants"]<3 or motion["hull"]<.12 or motion["median"]>1.35:
            return "unknown"
        if motion["drift"]>1.5 or motion["local_votes"]>=3:
            return "conflict"
    if r>12:
        return "conflict"
    return "direct" if r<=1 else "correct"


def correction_offset(x,y):
    """Remove only sub-tenth remainders as in the current M3 sampler."""
    return [round(i) if abs(i-round(i))<.10 else float(i) for i in (x,y)]


def apply_translation(b,x,y,offset):
    """Sample T2 on the complete native T1 grid. Never extrapolate a border."""
    from math import ceil, floor
    dx,dy=offset
    if (b.ndim!=3 or b.shape[-1]!=3 or b.dtype!=np.uint8 or not np.isfinite([dx,dy]).all()
            or hypot(dx,dy)>12.15 or type(x)!=int or type(y)!=int):
        raise ValueError("Invalid correction")
    if (x+floor(dx)<0 or y+floor(dy)<0 or y+ceil(dy)+256>b.shape[0] or x+ceil(dx)+256>b.shape[1]):
        return None
    if float(dx).is_integer() and float(dy).is_integer():
        i,j=x+int(dx),y+int(dy)
        return b[j:j+256,i:i+256].copy()
    gx,gy=np.meshgrid(np.arange(256,dtype="float32"),np.arange(256,dtype="float32"))
    return cv2.remap(b,gx+x+dx,gy+y+dy,cv2.INTER_LINEAR)
