"""Offline batch TinyCD via the MCP backend. No labels, annotations, prior decisions or language model."""
from __future__ import annotations

import argparse
from base64 import b64encode
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter, sleep

import numpy as np
import torch
from .data import ROOT, file_sha, digest, dump, emit
from .detect import WEIGHT

# Torch 2.1.2 environment shares only local OpenCV with the scene worker.
sys.path.append(str(ROOT/"mcp_services/scene_review/.venv/Lib/site-packages"))
import cv2
from mcp_services.tinycd.backend import BuildingDetector
from .benefit_data import (WORK, read, parents, read_parent, crop, branches, check, plans,
                           fingerprints, design)

MASKS = WORK/"masks"
WEIGHTS = ROOT/"RS-Weight/tinycd/levir_best.pth"


def prepare_tensor(batch, detector):
    # Vectorized torchvision ToTensor on RGB uint8, followed by the backend normalizer.
    frames = torch.from_numpy(np.stack(batch, axis=0)).permute(0,3,1,2).contiguous()
    normed = detector.model._normalize(frames.float().div_(255.0))
    return normed.to(detector.device)


def run_net(detector, pairs):
    tensors = [prepare_tensor(v,detector) for v in zip(*pairs,strict=True)]
    p = detector.model.model(*tensors)[:,0].cpu().numpy()
    check(p.shape == (len(pairs),256,256) and np.isfinite(p).all() and 0<=p.min()<=p.max()<=1,
          "Detector output invalid")
    return p


def load_jobs(rows):
    cases = {}
    refs = {}
    for r in rows:
        p = r["parent"]
        if p not in cases:
            cases[p] = read_parent(parents()[p])
        inp = crop(*cases[p],r)
        a = inp[0]
        images = branches(inp,r)
        check(digest(a.tobytes())==r["t1"] and r["inputs"] == {k:digest(b.tobytes()) for k,b in images.items()},
              "Geometry and detector received different arrays")
        for k,b in images.items():
            refs.setdefault((r["t1"],r["inputs"][k]),(a,b))
    return refs


def encode(p, base):
    mask = p>.5
    safe = np.clip(p,1e-7,1-1e-7)
    metrics = dict(mean_p=float(p.mean()), frac=float(mask.mean()),
                   confidence=float(np.abs(2*p-1).mean()),
                   entropy=float(-(safe*np.log(safe)+(1-safe)*np.log1p(-safe)).mean()))
    if base is not None:
        b = base>.5
        union = int((b | mask).sum())
        metrics.update(abs_diff=float(np.abs(p-base).mean()), disagree=float((mask!=b).mean()),
                       raw_only=float((b & ~mask).mean()), other_only=float((mask & ~b).mean()),
                       iou=float((b & mask).sum()/union) if union else None)
    return dict(bits=b64encode(np.packbits(mask).tobytes()).decode("ascii"),stats=metrics)


def predictions(rows, detector, batch):
    refs = load_jobs(rows)
    keys = list(refs)
    probs = {}
    elapsed = 0.
    for j in range(0,len(keys),batch):
        part = keys[j:j+batch]
        t = perf_counter()
        values = run_net(detector,[refs[k] for k in part])
        elapsed += perf_counter()-t
        probs.update(zip(part,values,strict=True))
    out = []
    for r in rows:
        raw = probs[r["t1"],r["inputs"]["raw"]]
        pred = {arm:encode(probs[r["t1"],h], raw if arm!="raw" else None) for arm,h in r["inputs"].items()}
        out.append(dict(case=r["case"],t1=r["t1"],inputs=r["inputs"],pred=pred))
    return out,len(keys),elapsed


def preflight(detector, batch):
    from PIL import Image
    from torchvision.transforms import ToTensor
    items = next(iter(parents().values()))
    a,b = [x[128:384,128:384].copy() for x in read_parent(items)]
    batch_input = [(a,b)]*batch
    actual = prepare_tensor([a,b],detector)
    expected = torch.stack([detector.model._normalize(ToTensor()(Image.fromarray(x))) for x in (a,b)])
    check(torch.equal(actual.cpu(),expected),"Preprocessing differs from checkpoint")
    one = run_net(detector,[(a,b)])[0]
    pred = run_net(detector,batch_input)
    delta = int(np.count_nonzero((pred[0]>.5)!=(one>.5)))
    check(delta<=12 and np.all((pred>.5)==(pred[:1]>.5)),"Inconsistent repeated masks")
    print("Preprocessing matched. Single vs batch differing pixels:",delta, flush=True)
    return delta


@torch.inference_mode()
def run(batch, follow):
    cv2.setNumThreads(1)
    check(read(WORK/"design.json")["files"]==fingerprints(), "Geometry program changed")
    check(file_sha(WEIGHTS)==WEIGHT,"Wrong detector")
    detector = BuildingDetector(WEIGHTS,device="cuda")
    check(not detector.model.model.training,"Detector not frozen")
    torch.backends.cudnn.benchmark = False
    meta = dict(weight=WEIGHT, batch=batch, cuda=torch.cuda.get_device_name(0),backend=detector.provenance(),
                cv=cv2.__version__,program=file_sha(Path(__file__)),design=file_sha(WORK/"design.json"),
                single_batch_diff=preflight(detector,batch))
    MASKS.mkdir(parents=True,exist_ok=True)
    if (MASKS/"setup.json").exists():
        check(read(MASKS/"setup.json")==meta,"Setup already frozen with different inputs")
    else:
        dump(MASKS/"setup.json",meta)
    # Parent-level checkpoints allow resumption and overlap with registration.
    t = perf_counter()
    ordered = list(parents())
    paths = {k:WORK/"parents"/(digest(k.encode())+".json") for k in ordered}
    waiting = list(ordered)
    last = perf_counter()
    n = count = 0
    while waiting:
        block = []
        units = 0
        for parent in waiting:
            gp = paths[parent]
            if not gp.exists():
                continue
            target = MASKS/gp.name
            if target.is_file():
                continue
            jobs = read(gp)
            check([q["case"] for q in jobs]==[q["case"] for q in design(parent,parents()[parent])],
                  "Unexpected cohort")
            units += len(jobs)
            block.append((parent,gp,target,jobs))
            if units>=60:
                break
        if not block:
            waiting = [k for k in waiting if not (MASKS/paths[k].name).exists()]
            if not waiting:
                break
            if not follow:
                print("Prepared cases exhausted, rerun after geometry",len(waiting),flush=True)
                return
            check(perf_counter()-last<180, "No additional geometry for 180s")
            sleep(1)
            continue
        last = perf_counter()
        records = [r for _,_,_,g in block for r in g]
        results,num,sec = predictions(records,detector,batch)
        pos = 0
        for parent,gp,target,jobs in block:
            data = dict(geometry=file_sha(gp), rows=results[pos:pos+len(jobs)],
                        # Accounting divided over parents for grouped forward passes.
                        infer_seconds=sec if pos==0 else 0, unique_forwards=num if pos==0 else 0)
            tmp = target.with_suffix(".partial")
            tmp.write_text(json.dumps(data,allow_nan=False,separators=(",",":")),encoding="utf8")
            tmp.replace(target)
            waiting.remove(parent)
            pos += len(jobs)
        count += num
        n += pos
        if n//300 != (n-pos)//300:
            print("cases",n,"detector inputs",count,"remaining parents",len(waiting),
                  "elapsed",round(perf_counter()-t,2),flush=True)
    end = perf_counter()
    while follow and not (WORK/"geometry.json").exists() and perf_counter()-end<60:
        sleep(1)
    index = plans()
    path = WORK/"predictions.jsonl"
    records = n = 0
    sec = 0.
    arms = Counter()
    with path.open("x",encoding="utf8") as stream:
        for name,gp in paths.items():
            info = read(MASKS/gp.name)
            check(info["geometry"]==file_sha(gp),"Geometry digest mismatch")
            jobs=read(gp)
            check(index[records:records+len(jobs)]==jobs,"Plan and shard differ")
            for row,plan in zip(info["rows"],jobs,strict=True):
                check(all(row[k]==plan[k] for k in ("case","t1","inputs")) and row["pred"].keys()==row["inputs"].keys(),
                      "Case or input mismatch")
                emit(stream,row)
                arms.update(row["inputs"].keys())
                records += 1
            n += info["unique_forwards"]
            sec += info["infer_seconds"]
    check(records==len(index),"Lost case")
    summary = dict(setup=meta, n=records, arms=dict(arms), inference_seconds=sec, unique_forwards=n,
                   predictions=file_sha(path), geometry=file_sha(WORK/"geometry.json"),
                   allocated_mb=torch.cuda.max_memory_allocated()/2**20)
    dump(WORK/"inference.json",summary)
    print(summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--batch",type=int,default=12)
    cli.add_argument("--follow",action="store_true")
    args=cli.parse_args()
    run(args.batch,args.follow)
