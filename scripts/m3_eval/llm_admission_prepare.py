"""Prepare a single-arm, blind model decision study using frozen public RGB chips."""
from __future__ import annotations

from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json
import sys
import cv2
import numpy as np

from algorithms.registration.structural import inspect,gray
from algorithms.registration.estimate import estimate_grid
from algorithms.registration.m3_screen import probe,image_profile
from algorithms.registration.m3_region import region_votes
from algorithms.registration.local_flow import residual_flow
from algorithms.registration.m3_patch import patch_motion
from .data import cases, read_pair, FROZEN
from .llm_admission_protocol import (HERE,ROOT,WORK,LIMIT,SEED,DOMAINS,CONDITIONS,GUIDE,SYSTEM,
                                     body,hash_of,digest,encoded,write,load)


def selection():
    source=cases()
    index={r["id"]:r for r in source}
    eligible=[r for r in source if r["split"]=="reserve" and r["domain"] in DOMAINS]
    schedule=[]
    def order(items,tag):
        return sorted(items,key=lambda r:hash_of([SEED,tag,r["id"]]))
    for domain in DOMAINS:
        choices=[r for r in eligible if r["domain"]==domain]
        identity=order([r for r in choices if r["suite"]=="controlled"and r["kind"]=="identity"],"anchors")[:6]
        parents={r["parent"]for r in identity}
        assert len(parents)==6
        natural={}
        for r in order(choices,"window"):
            if r["suite"]=="main" and r["kind"]=="natural" and r["parent"]not in parents:
                natural.setdefault(r["parent"],r)
        taken=order(natural.values(),"natural")[:24]
        assert len(taken)==24
        for r in taken:
            schedule.append(dict(condition="natural",row=r,peer=None))
        for j,r in enumerate(identity):
            peer=identity[(j+1)%len(identity)]
            a,b=index[r["source_key"]],index[peer["source_key"]]
            assert a["parent"]!=b["parent"] and a["kind"]==b["kind"]=="natural"
            for name in CONDITIONS:
                if name=="swap":
                    schedule.append(dict(condition=name,row=a,peer=b))
                else:
                    schedule.append(dict(condition=name,row=r,peer=None))
    assert len(schedule)==LIMIT
    assert len({j["row"]["parent"]for j in schedule})==90
    return sorted(schedule,key=lambda q:hash_of([SEED,"mix",q["row"]["id"],q["condition"]]))


def pair(job):
    r,k=job["row"],job["condition"]
    if k=="swap":
        return read_pair(r)[0],read_pair(job["peer"])[1],dict()
    if k=="natural":
        a,b=read_pair(r)
        return a,b,dict()
    # Starting point has a real tile, local object replacement, new lighting, blur and noise.
    # The 16 px margin supplies real content for all translations, never padding.
    a,b,x,y=read_pair(r,border=True)
    assert r["known"] and (x,y)==(16,16) and b.shape==(288,288,3)
    seed=int(hash_of((SEED,"perturb",r["sha256"]))[:16],16)
    rng=np.random.default_rng(seed)
    dx,dy=map(int,rng.choice([(u,v)for u in (-1,0,1) for v in (-1,0,1)if u or v]))
    off=int(rng.integers(6,10)) if k=="large"else int(k in ("mild","mixed"))
    shift=(off*dx,off*dy)
    nuisance=dict(whole=list(shift))
    # One displaced, feathered rectangle; the change patch is not a geometry label.
    u,v=np.meshgrid(np.arange(256,dtype=np.float32),np.arange(256,dtype=np.float32))
    map_x,map_y=u+x-shift[0],v+y-shift[1]
    if k in ("local","mixed"):
        r1,r2=map(int,rng.integers(24,41,2))
        cx,cy=[int(rng.choice([61,195])) for _ in range(2)]
        def weight(z,c,w):
            t=np.clip((np.abs(z-c)-w)/14.,0.,1.)
            return .5+.5*np.cos(t*np.pi)
        influence=weight(u,cx,r1)*weight(v,cy,r2)
        amplitude=int(rng.integers(6,10))*int(rng.choice([-1,1]))
        extra=(-dy*amplitude,dx*amplitude)
        map_x-=influence*extra[0]
        map_y-=influence*extra[1]
        nuisance.update(local=list(extra),cx=cx,cy=cy,width=2*r1,height=2*r2)
    if min(map_x.min(),map_y.min())<0 or max(map_x.max(),map_y.max())>286:
        raise ValueError("Out of support")
    after=cv2.remap(b,map_x,map_y,cv2.INTER_LINEAR)
    if k=="intact":
        assert np.array_equal(after,b[y:y+256,x:x+256])
    if k in ("mild","large"):
        ox,oy=shift
        assert np.array_equal(after,b[y-oy:y-oy+256,x-ox:x-ox+256])
    return a,after,nuisance


def brief(sites):
    if not sites:
        return dict(n=0,span=0,dx=None,dy=None,spread=None,ncc=None)
    vectors=np.array([(p["dx"],p["dy"])for p in sites])
    med=np.median(vectors,axis=0)
    return dict(n=len(sites),span=len({(p["x"]>=128,p["y"]>=128)for p in sites}),
                dx=round(float(med[0]),3),dy=round(float(med[1]),3),
                spread=round(float(np.quantile(np.linalg.norm(vectors-med,axis=1),.9)),3),
                ncc=round(float(np.median([p["ncc"] for p in sites])),4))


def cluster(n,point):
    return dict(n=n,dx=None if point is None else round(float(point[-2]),3),
                    dy=None if point is None else round(float(point[-1]),3))


def measurement(a,b):
    # No inferred risk classes, grades, scene labels, previous decisions or hints.
    f,g=gray(a),gray(b)
    z=inspect(f,g)
    phase=z["phase"]["global_phase"]
    flow=residual_flow(a,b)
    patches=patch_motion(a,b)
    if not flow["usable"]:
        raise ValueError("Unavailable LK")
    return dict(profile=image_profile(a,b),
                phase={k:round(float(phase[k]),4)for k in ("dx","dy","response")},
                anchors=brief(z["rigid"].get("anchors",[])),
                grid=brief(estimate_grid(f,g)["matches"]),
                regions=region_votes(a,b),sites=probe(a,b)["target"],
                clusters=dict(flow=cluster(flow["votes"],flow["point"]),
                              patch=cluster(patches["patch_votes"],patches["patch_peak"])))


def assemble(item):
    i,job=item
    a,b,hidden=pair(job)
    x=measurement(a,b)
    bdy=body(x)
    r=job["row"]
    info=dict(seq=i,condition=job["condition"],domain=r["domain"],parent=r["parent"],
              case=r["id"],input_sha=sha256(a.tobytes()+b.tobytes()).hexdigest(),
              hidden=hidden,peer=job["peer"]["id"] if job["peer"] else None)
    return dict(seq=i,features=x,request_sha=hash_of(bdy)),info


def freeze():
    cv2.setNumThreads(1)
    jobs=selection()
    print("Selected",len(jobs),Counter(t["condition"]for t in jobs),flush=True)
    with ThreadPoolExecutor(max_workers=3)as pool:
        values=list(pool.map(assemble,enumerate(jobs,1)))
    queue,key=map(list,zip(*values))
    if len(set(x["request_sha"]for x in queue))!=LIMIT or len(set(x["input_sha"]for x in key))!=LIMIT:
        raise ValueError("Duplicate inputs")
    parameters={"numbers":np.__version__,"cv":cv2.__version__,"master":digest(FROZEN/"freeze.json")}
    scripts=[HERE/(k+".py") for k in ("data","llm_admission_prepare","llm_admission_protocol",
                                      "llm_admission_live")]
    scripts+=[ROOT/"algorithms/registration"/(v+".py") for v in (
        "estimate","landmarks","structural","m3_screen","m3_region","local_flow","m3_patch")]
    pins={str(p.relative_to(ROOT).as_posix()):digest(p) for p in scripts}
    lock=dict(design=GUIDE,utc=datetime.now(timezone.utc).isoformat(),queue=hash_of(queue),key=hash_of(key),
              system=hash_of(SYSTEM),parameters=parameters,files=pins)
    folder=WORK/"frozen"
    folder.mkdir(parents=True,exist_ok=False)
    write(folder/"queue.json",queue)
    write(folder/"answer_key.json",key)
    write(folder/"protocol.json",lock)
    print("Frozen",hash_of(lock),len(values),"unique requests, numeric-only business features")


if __name__=="__main__":
    freeze()
