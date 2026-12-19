"""Veto coherent residual motion in a small part of a candidate; no image warping or certification."""
from __future__ import annotations
from math import hypot
import cv2
import numpy as np

from .structural import gray, _structure


def _contrast(rgb):
    # Normalize low-frequency exposure before tracking small residuals.
    detail=_structure(gray(rgb),gradients=False)
    return np.clip(128.+detail*48,0,255).astype(np.uint8)


def _similarity(a,b):
    first=a.astype(np.float32).ravel()
    second=b.astype(np.float32).ravel()
    first-=first.mean()
    second-=second.mean()
    denom=float(np.linalg.norm(first)*np.linalg.norm(second))
    return float(first@second)/denom if denom>1.e-6 else 0.


def residual_flow(first,second):
    """Return the strongest compact cluster of mutually consistent, supported motion vectors."""
    if any(x.shape!=(256,256,3) or x.dtype!=np.uint8 for x in (first,second)):
        raise ValueError("Two native RGB target windows are required")
    a,b=_contrast(first),_contrast(second)
    yy,xx=np.mgrid[10:247:6,10:247:6].astype(np.float32)
    p=np.stack((xx,yy),axis=-1).reshape(-1,1,2)
    opts=dict(winSize=(17,17),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.025))
    q,s,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,**opts)
    if q is None or not np.isfinite(q).all():
        return dict(usable=False,votes=0,point=None)
    t,u,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,**opts)
    if t is None or not np.isfinite(t).all():
        return dict(usable=False,votes=0,point=None)
    p,q,t=(z[:,0,:]for z in (p,q,t))
    offset=q-p
    length=np.linalg.norm(offset,axis=1)
    stable=((s[:,0]>0)&(u[:,0]>0)&(np.linalg.norm(t-p,axis=1)<.8)&(length>2.4)&(length<13)
            &((q>=9)&(q<247)).all(axis=1))
    pairs=[]
    for src,dest,d in zip(p[stable],q[stable],offset[stable]):
        x,y=map(int,src)
        tt=a[y-7:y+8,x-7:x+8]
        rr=cv2.getRectSubPix(b,(15,15),tuple(map(float,dest)))
        moved=_similarity(tt,rr)
        if moved>=.56 and moved-_similarity(tt,b[y-7:y+8,x-7:x+8])>=.18:
            pairs.append([x,y,float(d[0]),float(d[1])])
    if not pairs:
        return dict(usable=True,votes=0,point=None)
    records=np.asarray(pairs)
    best=0
    peak=None
    # Require spatial replication; no single track is a sufficient veto.
    for i in range(0,len(pairs),128):
        chunk=records[i:i+128]
        delta=chunk[:,None,:]-records[None,:,:]
        near=(np.sum(delta[:,:,:2]**2,axis=2)<=24**2)&(np.sum(delta[:,:,2:]**2,axis=2)<=1.05**2)
        count=near.sum(1)
        j=int(count.argmax())
        if int(count[j])>best:
            best=int(count[j])
            peak=pairs[i+j]
    return dict(usable=True,votes=best,point=peak)
