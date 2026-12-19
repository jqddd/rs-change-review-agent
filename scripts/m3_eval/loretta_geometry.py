"""Map reference pixels into sensed pixels. No decisions use labels or the applied perturbation."""
from __future__ import annotations

import numpy as np

from .cargo_bridge import GRID, author, matrix, scoring_mask, mean_displacement, cv2
from .benefit_data import LIMIT, full_grid_candidate, check

ARMS=("global","dense","hybrid")
X,Y=np.meshgrid(np.arange(256,dtype=np.float32),np.arange(256,dtype=np.float32))
POSITIONS=np.stack((X,Y),axis=-1)
CENTER=np.array([[127.5,127.5]],np.float32)
MIN_PIXELS=656   # ceil(256 x 256 x 0.01)

def offset(flow,good):
    check(flow.shape==(256,256,2) and good.shape==(256,256) and good.dtype==np.bool_ and
          np.isfinite(flow).all(),"Invalid flow")
    if int(good.sum())<MIN_PIXELS:
        return None
    return np.median(flow[good],axis=0).astype(np.float64).tolist()

def within(d):
    return d is not None and 0<float(np.hypot(*d))<=LIMIT

def norm(d):
    return np.hypot(d[...,0],d[...,1])

def mix(f,q,off):
    check(off is not None,"Missing support for hybrid")
    take=q & (norm(f)<=LIMIT)
    return np.where(take[...,None],f,np.asarray(off,dtype=np.float32))

def sample(dense,pts):
    grid=np.ascontiguousarray(pts.reshape(-1,1,2),dtype=np.float32)
    return cv2.remap(dense,grid,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,2)

def field_features(fwd,bwd):
    # Dense analogues for the 6 fields, preserving training and feature order.
    d=sample(fwd,GRID)
    z=GRID+d
    inside=((z>=0)&(z<=255)).all(axis=1)
    check(inside.any(),"No common points for forward-backward check")
    err=d[inside]+sample(bwd,z[inside])
    disp=float(norm(d).mean())
    c=GRID-GRID.mean(0)
    shift_z=z-z.mean(0)
    # Closest global isotropic scale and offset, least squares on the same 17 x 17 grid.
    scale=float((c*shift_z).sum()/(c*c).sum())
    valid=((POSITIONS+fwd>=0)&(POSITIONS+fwd<=255)).all(axis=2)
    v=[float(disp>4),disp,float(abs(np.log(max(1.e-6,scale)))),float(norm(sample(fwd,CENTER))[0]),
       float(norm(err).mean()),float(valid.mean())]
    return dict(zip(author.REGISTRATION_FEATURES,v,strict=True)),valid

def translation_features(fwd,bwd):
    mat=matrix(fwd)
    values=author.registration_features(mat,matrix(bwd),float(mean_displacement(mat,GRID)>4.),GRID,256)
    return values,scoring_mask([mat],256)

def remap(inp,d):
    _,raw,parent,x,y=inp
    check(parent.dtype==np.uint8 and np.array_equal(parent[y:y+256,x:x+256],raw),"Bad support")
    sx=(X+d[...,0])+x
    sy=(Y+d[...,1])+y
    check(np.all(np.isfinite(d)) and norm(d).max()<=LIMIT+1e-5 and sx.min()>=0 and sy.min()>=0 and
          sx.max()<=parent.shape[1]-1 and sy.max()<=parent.shape[0]-1,"Invalid sampling footprint")
    return cv2.remap(parent,sx,sy,cv2.INTER_LINEAR)

def candidates(inp,fields,matched):
    a,b=fields
    u,v=matched
    shifts=[offset(a,u),offset(b,v)]
    fwd,back=shifts
    mag=norm(a)
    details=dict(dx=fwd[0] if fwd is not None else None,dy=fwd[1] if fwd is not None else None,
                 back_dx=back[0] if back is not None else None,back_dy=back[1] if back is not None else None,
                 support=float(u.mean()),back_support=float(v.mean()),max_displacement=float(mag.max()),
                 over_limit=float((mag>LIMIT).mean()))
    proposed={}
    for arm in ARMS:
        reason="ready"; state="ready";frame=None;reg=valid=None
        if arm=="dense":
            if mag.max()>LIMIT: reason="dense_exceeds_limit"
            elif mag.max()==0: reason="no_op"
        elif fwd is None: reason="insufficient_support"
        elif not within(fwd):
            reason="no_op" if np.hypot(*fwd)==0 else "median_exceeds_limit"
        if reason!="ready":
            state="no_candidate"
        elif arm=="global":
            frame=full_grid_candidate(inp[1],inp[2],inp[3],inp[4],fwd)
            check(frame is not None,"Genuine margins required")
            if back is not None: reg,valid=translation_features(fwd,back)
        elif arm=="dense":
            frame=remap(inp,a)
            reg,valid=field_features(a,b)
        else:
            flow=mix(a,u,fwd)
            frame=remap(inp,flow)
            if back is not None: reg,valid=field_features(flow,mix(b,v,back))
        if frame is not None and reg is None:
            reason="reverse_support"; state="no_reverse"
        if reg is None:
            reg,valid=translation_features([0.,0.],[0.,0.])
        check(tuple(reg)==author.REGISTRATION_FEATURES and np.isfinite(list(reg.values())).all() and
              np.isclose(valid.mean(),reg["aligned_valid_fraction"]),"Wrong geometry features")
        proposed[arm]=(frame,dict(state=state,reason=reason,reg=reg),valid)
    return proposed,details

def check_geometry():
    # Exercise both signs and axes on genuine borders, two independent inverse fields and no-match cases.
    rng=np.random.default_rng(701)
    b=rng.integers(0,256,(320,320,3),dtype=np.uint8)
    a=b[32:288,32:288].copy()
    ones=np.ones((2,256,256),np.bool_)
    for dx,dy in [(0,10),(-6,0),(0,-2),(2,0),(3.5,-1.25),(0,0),(20,0)]:
        f=np.broadcast_to(np.array([dx,dy],np.float32),(256,256,2)).copy()
        img=cv2.remap(b,X+32+dx,Y+32+dy,cv2.INTER_LINEAR) if dx or dy else a.copy()
        out,meta=candidates((a,a,b,32,32),np.stack([f,-f]),ones)
        for arm,(rgb,q,v) in out.items():
            ok=0<np.hypot(dx,dy)<=LIMIT
            check((q['state']=='ready')==ok and (rgb is not None)==ok,'Wrong hard limit')
            if ok:
                check(np.array_equal(img,rgb),'Direction or border changed '+arm)
                check(q['reg']['forward_backward_px']<1e-5,'Roundtrip '+arm)
                check(abs(q['reg']['estimate_displacement_px']-np.hypot(dx,dy))<1e-4,'Displacement')
    f=np.full((256,256,2),2.,np.float32)
    f[0,0]=[19.,1.]
    inp=(a,a,b,32,32)
    s=ones.copy()
    s[1]=False
    out,_=candidates(inp,np.stack((f,-f)),s)
    check(out["global"][1]["state"]=="no_reverse" and out["dense"][1]["state"]=="no_candidate" and
          out["hybrid"][1]["state"]=="no_reverse","Failure path")
    out,_=candidates(inp,np.stack((f,-f)),ones)
    check(np.array_equal(out["global"][0],out["hybrid"][0]),"Outlier not replaced")
    s[:]=False
    out,_=candidates(inp,np.stack((f,-f)),s)
    check(all(v[0] is None for v in out.values()),"Abstention")
    print("Geometry, pixel centres, axes, border support, inverse estimate, hard limits, abstention: OK")

if __name__=="__main__":
    check_geometry()
