"""Local-only follow-up for M3 review. No label inputs, external requests, or publication.

The model's action is preserved separately. A region with repeatable foreground
is a review aid, never an alignment certificate or an additional accepted pixel.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np

from .m3_patch import _peak
from .m3_post_evidence import _check
from .m3_screen import _structure
from .motion import apply_translation


def _suspected_motion(a,b):
    """Locate multiple groups of displaced, reciprocal patches using M3's 8-vote support."""
    aa,bb=_structure(a),_structure(b)
    centers=[]
    for y in range(24,233,8):
        for x in range(24,233,8):
            p=_peak(aa,bb,x,y)
            if p is None:
                continue
            u,v=p
            if hypot(u,v)<=4 or min(x+u,y+v)<21 or max(x+u,y+v)>235:
                continue
            q=_peak(bb,aa,x+u,y+v)
            if q is not None and (q[0]+u)**2+(q[1]+v)**2<=2:
                centers.append((x,y,u,v))
    motion=np.zeros((256,256),np.uint8)
    if len(centers)>=8:
        data=np.asarray(centers,dtype=np.int32)
        for j,(x,y,_,_) in enumerate(centers):
            delta=data-data[j]
            close=data[((delta[:,:2]**2).sum(1)<=24**2)&((delta[:,2:]**2).sum(1)<=2)]
            if len(close)>=8 and np.ptp(close[:,0])>=8 and np.ptp(close[:,1])>=8:
                # Include the patch footprint and the immediately surrounding search area.
                cv2.circle(motion,(x,y),21,1,-1)
    return motion


def _boxes(mask):
    count,_,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
    return [[int(x),int(y),int(x+w),int(y+h)]for x,y,w,h,area in
            sorted(stats[1:count],key=lambda z:-z[4])]


@dataclass(frozen=True)
class ReviewLayers:
    motion: np.ndarray
    disagreement: np.ndarray
    overlap: np.ndarray
    priority_boxes: list


def review_layers(a,b,mask,flip,post,locations):
    """Separate geometric risk, flip disagreement, and stable review evidence on original T1."""
    _check(a,b,mask,flip)
    if int(mask.sum())!=post["mask"]["pixels"] or int((mask&flip).sum())!=post["mask"]["intersection"]:
        raise ValueError("candidate_statistics_changed")
    motion=_suspected_motion(a,b)
    for s in locations:
        k=s["tool"]
        if k not in ("flow","patch") or s["votes"]!=post[k]["votes"]:
            raise ValueError("changed_motion_evidence")
        l,t,r,d=s["box"]
        if not (0<=l<r<=256 and 0<=t<d<=256):
            raise ValueError("invalid_roi")
        amplitude=post[k]["amplitude"]
        if ((k=="flow" and s["votes"]>=25 and amplitude>3)or
                (k=="patch" and s["votes"]>=8 and amplitude>4)):
            motion[t:d,l:r]=1
    disagreement=mask^flip
    overlap=mask&flip&(1-motion)
    return ReviewLayers(motion,disagreement,overlap,_boxes(motion))


def full_grid_candidate(after,parent,x,y,offset):
    """Use only genuine T2 margins. Never feed black padding into a detector."""
    if (type(x)is not int or type(y)is not int or min(x,y)<0 or
            parent.dtype!=np.uint8 or parent.ndim!=3 or parent.shape[2]!=3 or
            after.shape!=(256,256,3)or after.dtype!=np.uint8 or
            not np.array_equal(parent[y:y+256,x:x+256],after)):
        raise ValueError("unverified_surroundings")
    if len(offset)!=2 or any(type(v) not in (int,float) or not np.isfinite(v) for v in offset):
        raise ValueError("invalid_offset")
    if hypot(*offset)>12.15:
        return None
    return apply_translation(parent,x,y,offset)
