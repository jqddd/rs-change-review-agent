"""Freeze image-only shards shared by the isolated LoRetta and TinyCD workers."""
from __future__ import annotations
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .cargo_source import HOME as ARCHIVE, ROOT, ensure, sha

BASE=ROOT/"work/m3-loretta-20261218"
REPORT=ROOT/"reports/m3-loretta-20261218"
INPUT=BASE/"pairs"
MATCH=BASE/"matches"
RESULT=BASE/"detector"
SOURCE=Path(__file__).resolve().parent
PROTOCOL=SOURCE/"loretta_protocol.md"
LREV="9815734d6c4e191ba1f9ca0a4eb7889771e2787f"
LWEIGHT="9aca8bc46f1e1f653ae7ab31354d45461a462b8142af90fcc07dc6f1f1572589"
VENDOR=BASE/"vendor"/("LoRetta-"+LREV)

def read(p):
    return json.loads(p.read_bytes())

def save(p,obj):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1),encoding="utf-8")
    tmp.replace(p)

def main():
    from .cargo_bridge import groups, partition, cv2, WORK
    from .cargo_logits import stem
    from .benefit_data import parents, read_parent, crop, digest
    cv2.setNumThreads(1)
    g=groups()
    splits=partition(g)
    ensure(splits==read(ARCHIVE/"split.json"),"Unexpected role")
    INPUT.mkdir(parents=True,exist_ok=True)
    ids=[]
    started=perf_counter()
    for i,(p,rows) in enumerate(g.items()):
        k=stem(p)
        a,b=read_parent(parents()[p])
        images=[]
        for r,_ in rows:
            t1,t2=crop(a,b,r)[:2]
            ensure(digest(t1.tobytes())==r["t1"] and digest(t2.tobytes())==r["inputs"]["raw"],"Image mismatch")
            images.append((t1,t2))
        pairs=np.asarray(images)
        dest=INPUT/(k+".npy")
        ensure(pairs.shape==(45,2,256,256,3) and pairs.dtype==np.uint8,"Bad shapes")
        if dest.exists():
            ensure(np.array_equal(np.load(dest,allow_pickle=False),pairs),"Bad input shard")
        else:
            with dest.with_suffix('.part').open('wb') as f:
                np.save(f,pairs,allow_pickle=False)
            dest.with_suffix('.part').replace(dest)
        ids.append(dict(id=k,sha=sha(dest),development=splits[p]!="holdout"))
        if i%20==0: print('RGB',i+1,'of',len(g),round(perf_counter()-started,1),'s',flush=True)
    ensure(len(ids)==176 and sum(q["development"] for q in ids)==64,"Population changed")
    save(BASE/"pairs.json",dict(tiles=ids,original=sha(WORK/"geometry.json"),split=sha(ARCHIVE/"split.json"),
                                program=sha(Path(__file__)),shape=list(pairs.shape)))
    print('verified T1/T2',len(ids)*45,'in',round(perf_counter()-started,1),'s',flush=True)

if __name__=='__main__':
    main()
