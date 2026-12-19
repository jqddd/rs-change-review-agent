"""Geometry evidence measured *after* a private building-change proposal.

The same pixel grid and model are used twice. The second binary mask must already
be mapped back from a horizontal flip. No source/dataset IDs, GT, or model scores.
"""
from __future__ import annotations

from math import hypot
import cv2
import numpy as np

from .local_flow import residual_flow
from .m3_patch import patch_motion
from .m3_screen import _structure


def _number(x):
    if x is None:
        return None
    y=float(x)
    if not np.isfinite(y):
        raise ValueError("nonfinite_post_measurement")
    return round(y,5)


def _ratio(x,y):
    return _number(x/y) if y else None


def _check(a,b,m,f):
    if any(not isinstance(z,np.ndarray) or z.dtype!=np.uint8 or z.shape!=(256,256,3)
           for z in (a,b)):
        raise ValueError("native_rgb256_required")
    if any(not isinstance(z,np.ndarray) or z.dtype!=np.uint8 or z.shape!=(256,256)
           or not np.isin(z,[0,1]).all() for z in (m,f)):
        raise ValueError("native_binary256_required")


def _components(mask,flip):
    n,_,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
    areas=stats[1:,cv2.CC_STAT_AREA]
    edge=int(mask.sum())-int(mask[4:-4,4:-4].sum())
    count=int(mask.sum())
    common=int((mask&flip).sum())
    union=int((mask|flip).sum())
    return dict(pixels=count,components=n-1,regions_ge16=int((areas>=16).sum()),
                largest_px=int(areas.max()) if n>1 else 0,
                speckle_px=int(areas[areas<16].sum()),edge_px=edge,
                flip_pixels=int(flip.sum()),intersection=common,union=union,
                flip_iou=_ratio(common,union))


def _on_background(a,b,bg):
    """Signed detail NCC, masking both endpoints separately at each candidate offset.

    Using six window sums keeps support identical within each NCC calculation.
    Disallow a high correlation created by comparing almost no remaining pixels.
    """
    margin=12
    w=bg.astype(np.float32)
    area=float(w.size)
    base=int(w.sum())
    empty=dict(usable_fraction=_number(base/area),dx=None,dy=None,ncc=None,zero_ncc=None,
               competing_gap=None,peak_strength=None)
    if base<4096:
        return empty
    x,y=(_structure(z).astype(np.float32)*w for z in (a,b))
    def corr(src,dst):
        sub=src[margin:-margin,margin:-margin]
        return cv2.matchTemplate(dst,sub,cv2.TM_CCORR).astype(np.float64)
    n=np.rint(corr(w,w))
    support=(n>=max(4096,.60*n[margin,margin]))
    n=np.maximum(n,1.)
    xsum,ysum=corr(x,w),corr(w,y)
    xv=corr(x*x,w)-xsum*xsum/n
    yv=corr(w,y*y)-ysum*ysum/n
    xy=corr(x,y)-xsum*ysum/n
    useful=support & (xv>n*.0001)&(yv>n*.0001)
    if not useful[margin,margin] or useful.sum()<25:
        return empty
    coeff=np.full(n.shape,-np.inf)
    coeff[useful]=np.clip(xy[useful]/np.sqrt(xv[useful]*yv[useful]),-1.,1.)
    v,u=np.unravel_index(coeff.argmax(),coeff.shape)
    yy,xx=np.indices(n.shape)
    rivals=coeff[useful & ((xx-u)**2+(yy-v)**2>9)]
    if rivals.size<8:
        return empty
    peak=coeff[v,u]
    return dict(usable_fraction=empty["usable_fraction"],dx=int(u)-margin,dy=int(v)-margin,
                ncc=_number(peak),zero_ncc=_number(coeff[margin,margin]),
                competing_gap=_number(peak-rivals.max()),
                peak_strength=_number((peak-rivals.mean())/max(float(rivals.std()),1e-4)))


def _cluster(n,point,mask,ref):
    if point is None:
        if n:
            raise ValueError("missing_motion_cluster")
        return dict(votes=0,amplitude=None,relative_to_background=None,
                    local_occupancy=None,fraction_of_mask=None)
    x,y,dx,dy=point
    yy,xx=np.ogrid[:256,:256]
    disk=(xx-x)**2+(yy-y)**2<=24**2
    overlap=int(mask[disk].sum())
    delta=None if ref["dx"] is None else hypot(dx-ref["dx"],dy-ref["dy"])
    return dict(votes=int(n),amplitude=_number(hypot(dx,dy)),relative_to_background=_number(delta),
                local_occupancy=_ratio(overlap,int(disk.sum())),
                fraction_of_mask=_ratio(overlap,int(mask.sum())))


def post_evidence(a,b,mask,flip):
    """Return anonymous measurements plus private, advisory ROI centers for local follow-up."""
    _check(a,b,mask,flip)
    bg=1-cv2.dilate(mask|flip,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
    background=_on_background(a,b,bg)
    flow=residual_flow(a,b)
    patch=patch_motion(a,b)
    if flow.get("usable") is not True:
        raise ValueError("missing_flow")
    f,p=flow["point"],patch["patch_peak"]
    summary=dict(mask=_components(mask,flip),background=background,
        flow=_cluster(flow["votes"],f,mask,background),
        patch=_cluster(patch["patch_votes"],p,mask,background),
        cluster_center_separation=None if f is None or p is None else _number(hypot(f[0]-p[0],f[1]-p[1])),
        cluster_vector_difference=None if f is None or p is None else _number(hypot(f[2]-p[2],f[3]-p[3])))
    locations=[]
    for method,site in (("flow",f),("patch",p)):
        if site is not None:
            x,y=map(int,site[:2])
            locations.append(dict(tool=method, votes=summary[method]["votes"],
                box=[max(0,x-32),max(0,y-32),min(256,x+33),min(256,y+33)]))
    return summary,locations
