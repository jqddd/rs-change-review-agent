"""Supplementary component checks on public data lacking the operational input metadata."""
from pathlib import Path
import sys,os,json,hashlib
D=Path(__file__).resolve().parent
S=D.parent/"source"
sys.path.insert(0,str(S))
OUT=D/"component_diagnostics"
def xview(operation):
    from scripts import evaluate_xview2_coverage as ref
    ref.ROOT=OUT
    ref.DATA=D/"data/xview"
    ref.ARCHIVE=ref.DATA/ref.ARCHIVE.name
    count=156
    if operation=="prepare":
        ref.prepare(count)
    elif operation=="run":
        os.environ["RS_WEIGHT_PATH"]=str(D.parents[2]/"Change-Agent-Mac/RS-Weight/changeos/changeos_r18.pt")
        ref.evaluate(count,"cpu")
    else:raise ValueError("unknown phase")

def cloud():
    from setup_tools import sha,load,save
    from scripts.evaluate_hkscd_coverage import SIZE,HALO,read_cloud,select_rect,prepare_cloud,digest_json,counts,aggregate
    from algorithms.c2c.inference import distances
    import numpy as np
    hashes=["93bc5a1944f731bd3bbfa4651377608ef8d85e8036daa1b599f76b81bb62692d","db758e95a56268a29d42aec0634af28f126f6dbb0c3fe887c6bb98fae2cb4727"]
    clouds=[]
    for i,h in enumerate(hashes):
        p=D/"data/point"/f"pointCloud{i}.ply"
        assert sha(p)==h
        clouds.append(read_cloud(p))
    q=load(D/"protocol/cloud.json")[0]
    threshold=load(q['paths']['manifest'])["policy"]["distance_threshold_m"]
    assert threshold==.3
    a,b=clouds
    locations=[(x,y) for x in range(-384,384,SIZE) for y in range(-336,336,SIZE)]
    locations.sort(key=lambda cell:digest_json(["hkscd-11-NE-12B-fixed-test-v1",*cell]))
    rows=[];outside=[]
    dest=OUT/"hkscd-c2c"
    dest.mkdir(parents=True,exist_ok=True)
    for x,y in locations:
        if any(np.count_nonzero(select_rect(c,x,y))<1000 for c in clouds):
            outside.append([x,y]);continue
        left,_,_=prepare_cloud(a,select_rect(a,x,y,HALO),x,y)
        right,truth,inside=prepare_cloud(b,select_rect(b,x,y,HALO),x,y)
        assert len(left)<=200000 and len(right)<=200000
        d,_=distances(left,right)
        assert np.isfinite(d).all()
        pred=d[inside]>threshold
        path=dest/f"d-{x}-{y}.npy"
        np.save(path,d[inside],allow_pickle=False)
        c=counts(pred,truth[inside])
        rows.append(dict(x=x,y=y,scored=int(inside.sum()),distance_sha256=sha(path),metrics=c))
        if len(rows)%32==0:print("C2C",len(rows),flush=True)
    res=dict(samples=len(rows),source=hashes,tile_m=SIZE,halo_m=HALO,threshold_m=threshold,excluded=outside,scored=sum(x["scored"] for x in rows),
         implementation=sha(S/"algorithms/c2c/inference.py"),direction="T2-to-T1",
         limitation="Kernel-level only. No date or registration-uncertainty claims. Unsigned distances vs annotated cd_type, no statistical significance.",
         metrics=aggregate([r["metrics"] for r in rows]))
    save(dest/"summary.json",res);save(dest/"details.json",rows)
    print(len(rows),res["scored"],res["metrics"])
if __name__=="__main__":
    if sys.argv[1]=="cloud":cloud()
    else:xview(sys.argv[1])
