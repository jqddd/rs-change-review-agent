"""Replay frozen M3 candidate pairs and capture unmodified TinyCD pre-sigmoid logits."""
from __future__ import annotations

from collections import Counter,defaultdict
from pathlib import Path
from time import perf_counter
import json
import torch
import numpy as np
from .benefit_infer import (WEIGHTS, WEIGHT, BuildingDetector, prepare_tensor, cv2, preflight,
                            check, parents, read_parent, crop, branches, plans, digest, WORK, file_sha, read)
from .benefit_data import full_grid_candidate
from .benefit_ncc import extra_rows
from .cargo_source import HOME,sha

DIR=HOME/"logits"
ARMS=("ncc","phase","m3")
BATCH=12


def freeze(path,data):
    text=json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1)
    tmp=path.with_suffix(".staging")
    tmp.write_text(text,encoding="utf-8")
    tmp.replace(path)


def groups():
    group=defaultdict(list)
    for r,z in zip(plans(),extra_rows(),strict=True):
        if r["suite"]!="grid":
            continue
        check(r["case"]==z["case"] and r["t1"]==z["t1"] and r["inputs"]["raw"]==z["raw"],"Cohort mismatch")
        group[r["parent"]].append((r,z))
    check(len(group)==176 and all(len(g)==45 for g in group.values()),"Bad grouping")
    return group


def pairs(group):
    orig=read_parent(parents()[group[0][0]["parent"]])
    index=[]
    refs={}
    pairs=[]
    for r,z in group:
        inp=crop(*orig,r)
        a,raw,b,x,y=inp
        images=branches(inp,r)
        hashes=dict(r["inputs"])
        if z["arm"]:
            check(z["arm"]=="ncc","Unexpected NCC")
            images["ncc"]=full_grid_candidate(raw,b,x,y,z["offset"])
            hashes["ncc"]=z["candidate"]
        check(digest(a.tobytes())==r["t1"] and hashes=={k:digest(v.tobytes()) for k,v in images.items()},
              "Input bytes differ from paired registration audit")
        at={}
        for k,v in images.items():
            key=(r["t1"],hashes[k])
            if key not in refs:
                refs[key]=len(pairs)
                pairs.append((a,v))
            at[k]=refs[key]
        index.append(dict(case=r["case"],at=at))
    return index,pairs


def stem(parent):
    return digest(parent.encode("utf8"))


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    deps={name:sha(WORK/(name+".json")) for name in ("geometry","design","ncc","inference","ncc_inference")}
    archived=read(WORK/"inference.json")
    check(sha(WEIGHTS)==WEIGHT==archived["setup"]["weight"] and BATCH==archived["setup"]["batch"],"Wrong detector")
    DIR.mkdir(parents=True,exist_ok=True)
    detector=BuildingDetector(WEIGHTS,device="cuda")
    net=detector.model.model
    check(not net.training and detector.provenance()==archived["setup"]["backend"],"Backend changed")
    torch.backends.cudnn.benchmark=False
    diff=preflight(detector,BATCH)
    heads=[(n,m) for n,m in net._classify.named_modules() if isinstance(m,torch.nn.Sigmoid)]
    check(len(heads)==1,"Unexpected output head")
    buf=[]
    tok=heads[0][1].register_forward_pre_hook(lambda m,arg:buf.append(arg[0].detach()))
    meta=dict(backend=detector.provenance(),head=heads[0][0],batch=BATCH,weight=WEIGHT,
              gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),cv=cv2.__version__,
              numpy=np.__version__,deps=deps,program=sha(Path(__file__)),preflight_difference=diff)
    setup=DIR/"setup.json"
    if setup.exists():
        check(read(setup)==meta,"GPU replay settings changed")
    else:
        freeze(setup,meta)
    start=perf_counter()
    idx={}
    counts=Counter()
    total=0
    for i,(p,rows) in enumerate(groups().items(),1):
        d=stem(p)
        jp=DIR/(d+".json")
        arr=DIR/(d+".npy")
        if jp.exists():
            data=read(jp)
            check(sha(arr)==data["sha"] and data["setup"]==sha(setup),"Damaged logit shard")
        else:
            index,images=pairs(rows)
            logits=np.empty((len(images),256,256),dtype=np.float32)
            secs=0.
            for j in range(0,len(images),BATCH):
                batch=images[j:j+BATCH]
                t=perf_counter()
                inputs=[prepare_tensor(v,detector) for v in zip(*batch,strict=True)]
                output=net(*inputs)
                check(len(buf)==1,"Multiple outputs")
                z=buf.pop()
                check(z.shape==(len(batch),1,256,256) and torch.equal(z.sigmoid(),output),"Head capture mismatch")
                logits[j:j+len(batch)]=z[:,0].cpu().numpy()
                secs+=perf_counter()-t
            check(np.isfinite(logits).all(),"Bad logits")
            with arr.with_suffix(".partial").open("wb") as f:
                np.save(f,logits,allow_pickle=False)
            arr.with_suffix(".partial").replace(arr)
            data=dict(parent=p,setup=sha(setup),index=index,sha=sha(arr),n=len(logits),seconds=secs)
            freeze(jp,data)
        check(data["parent"]==p and [q["case"] for q in data["index"]]==[r["case"] for r,z in rows],"Wrong shard")
        idx[p]=sha(jp)
        for q in data["index"]:
            counts.update(q["at"].keys())
        total+=data["n"]
        if i==1 or i%10==0 or i==176:
            print("tiles",i,"unique forwards",total,"elapsed",round(perf_counter()-start,2),flush=True)
    tok.remove()
    check(counts==dict(raw=7920,ncc=7153,phase=4484,m3=627),"Wrong proposal counts "+str(counts))
    freeze(HOME/"logits.json",dict(parents=idx,settings=meta,counts=dict(counts),unique=total,
                                    peak_mb=torch.cuda.max_memory_allocated()/2**20))
    print("Logits complete",counts,total,flush=True)


if __name__=="__main__":
    run()
