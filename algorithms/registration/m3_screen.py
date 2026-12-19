"""Independent, advisory evidence on the native pixel grid. Never estimates or applies a warp."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

METHOD = "m3_bitemporal_support_1"


def _gray(rgb):
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.shape not in ((256,256,3),(512,512,3)):
        raise ValueError("Expected an unscaled 256 or 512 RGB8 window")
    return Image.fromarray(rgb).convert("L")


def _describe(rgb):
    im = _gray(rgb)
    y = np.asarray(im, dtype=np.float32)
    fine = y - np.asarray(im.filter(ImageFilter.GaussianBlur(3)),dtype=np.float32)
    p = np.bincount(y.astype(np.uint8).ravel(), minlength=256) / y.size
    p = p[p>0]
    values = dict(luminance=float(y.mean()), contrast=float(y.std()),
                  entropy=float(-(p*np.log2(p)).sum()), detail=float(fine.std()),
                  clipped=float(np.mean((y<=3)|(y>=252))))
    return {k:round(v,4) for k,v in values.items()}, fine


def image_profile(first, second):
    """Image-derived quantities only. A patch's zero-shift similarity cannot certify geometry."""
    if first.shape != second.shape or first.shape != (256,256,3):
        raise ValueError("Expected a native target")
    before, a = _describe(first)
    after, b = _describe(second)
    def blocks(x):
        z = x.reshape(4,64,4,64).transpose(0,2,1,3).reshape(4,4,-1)
        return z-z.mean(axis=2,keepdims=True)
    a,b = blocks(a),blocks(b)
    norm = np.maximum(1e-5, np.sqrt(np.sum(a*a,axis=2)*np.sum(b*b,axis=2)))
    cor = np.clip(np.sum(a*b,axis=2)/norm,-1.,1.)
    return dict(width=256,height=256,channels=3,before=before,after=after,
                exposure_gap=round(abs(before["luminance"]-after["luminance"]),4),
                detail_ratio=round(min(before["detail"],after["detail"])/
                    max(before["detail"],after["detail"],.0001),4),
                median_similarity=round(float(np.median(cor)),4),
                matching_blocks=int((cor>=.18).sum()),
                matching_quadrants=int((cor.reshape(2,2,2,2).max(axis=(1,3))>=.18).sum()))


def _structure(rgb):
    import cv2
    a = np.asarray(_gray(rgb),dtype=np.float32)
    detail = cv2.GaussianBlur(a,(5,5),.8)-cv2.GaussianBlur(a,(0,0),4.5)
    energy = cv2.GaussianBlur(detail*detail,(0,0),6.)
    return detail/np.sqrt(energy+2.25)


def _peak(a,b,x,y,r=20,margin=12):
    import cv2
    patch=a[y-r:y+r,x-r:x+r]
    if patch.std()<.25:
        return None
    n=r+margin
    field=cv2.matchTemplate(b[y-n:y+n,x-n:x+n],patch,cv2.TM_CCOEFF_NORMED)
    _,peak,_,(u,v)=cv2.minMaxLoc(field)
    if peak<.26:
        return None
    field[max(0,v-2):v+3,max(0,u-2):u+3]=-1
    return (u-margin,v-margin,peak,peak-float(field.max()))


def _sites(a,b,points):
    """Count separated, reciprocal evidence for and against a small translation."""
    good, displaced, strong = [],[],0
    for x,y in points:
        p=_peak(a,b,x,y)
        if p is None:
            continue
        dx,dy,peak,gap=p
        if gap<.045:
            continue
        if min(x+dx,y+dy)<32 or max(x+dx,y+dy)>a.shape[0]-32:
            continue
        q=_peak(b,a,x+dx,y+dy)
        if q is None or (q[0]+dx)**2+(q[1]+dy)**2>2 or min(gap,q[3])<.045:
            continue
        strength=min(peak,q[2])
        if dx*dx+dy*dy<=8:
            good.append((x,y,dx,dy,strength))
        else:
            displaced.append((x,y,dx,dy,strength))
            strong+=int(strength>=.48)
    center=a.shape[0]/2
    coherent=sum(any((p[2]-q[2])**2+(p[3]-q[3])**2<=2 for q in displaced[:i])
                 for i,p in enumerate(displaced))
    return dict(small=len(good),far=len(displaced),strong_far=strong,far_consensus=coherent,
                quadrants=len({(x>=center,y>=center)for x,y,*_ in good}),
                stationary=sum(dx*dx+dy*dy<=2 for x,y,dx,dy,c in good),
                distinct=sum(c>=.40 for x,y,u,v,c in good),
                strongest=round(max((m[4]for m in good),default=0.),4))


def probe(first,second,*,mode="local"):
    """A wide probe checks the same target and independently samples its surroundings."""
    if mode not in ("local","context") or first.shape!=second.shape:
        raise ValueError("Invalid probe")
    if mode=="context":
        if first.shape!=(512,512,3):
            raise ValueError("Genuine context required")
        a,b=(_structure(x) for x in (first,second))
        ring=_sites(a,b,[(x,y) for y in range(48,465,52) for x in range(48,465,52)
                          if x<=96 or x>=416 or y<=96 or y>=416])
        first,second=(rgb[128:384,128:384] for rgb in (first,second))
    else:
        ring=None
    if first.shape!=(256,256,3):
        raise ValueError("Wrong target")
    a,b=(_structure(x) for x in (first,second))
    target=_sites(a,b,[(x,y)for y in range(40,217,44) for x in range(40,217,44)])
    return dict(method=METHOD,mode=mode,target=target,surroundings=ring)
