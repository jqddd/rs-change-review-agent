"""Exploratory matching control specified after observing abstention, before reading scores.

Use the existing whole-image vote from the four-region structural NCC. Accept
nonzero proposals up to the same 12.15 px bound, without thresholding the NCC
or looking at image IDs, shift labels, change maps or annotations. Reuse the
same TinyCD frontend and weights. Never dispatch or publish the proposed warp.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from .data import ROOT, checked, digest, file_sha, dump, emit
from .detect import WEIGHT


def proposal(inp):
    from algorithms.registration.m3_region import region_votes
    from .benefit_data import bounded, full_grid_candidate, patch_with_native_edge
    a,raw,b,x,y = inp
    start = perf_counter()
    votes = region_votes(a,raw)
    elapsed = 1000*(perf_counter()-start)
    off = [votes["whole"][k] for k in ("dx","dy")]
    valid = bounded(off)
    full = full_grid_candidate(raw,b,x,y,off) if valid else None
    return dict(offset=off, vote=votes, ms=elapsed), full


def extra_plan():
    from .benefit_data import WORK, read, check, plans, crop, parents, read_parent, patch_with_native_edge, bounded
    import cv2
    cv2.setNumThreads(1)
    meta = dict(program=file_sha(Path(__file__)), base=file_sha(WORK/"geometry.json"), cv=cv2.__version__,
                registration=file_sha(ROOT/"algorithms/registration/m3_region.py"),
                structure=file_sha(ROOT/"algorithms/registration/m3_screen.py"),
                detector=file_sha(Path(__file__).with_name("benefit_infer.py")))
    cache = {}
    target = WORK/"ncc.jsonl"
    with target.open("x",encoding="utf8") as stream:
        for i,r in enumerate(plans(),1):
            p = r["parent"]
            if p not in cache:
                cache = {p:read_parent(parents()[p])}
            inp = crop(*cache[p],r)
            a,raw = inp[:2]
            check(digest(a.tobytes())==r["t1"] and digest(raw.tobytes())==r["inputs"]["raw"],
                  "Supplement received different input")
            entry,full = proposal(inp)
            offset = entry["offset"]
            dest = None
            if full is not None:
                dest = "ncc"
            elif bounded(offset) and r["suite"]=="old":
                full = patch_with_native_edge(raw,offset)
                dest = "ncc_edge"
            elif bounded(offset):
                raise ValueError("Missing grid data")
            emit(stream,dict(**entry, case=r["case"],t1=r["t1"],raw=r["inputs"]["raw"],arm=dest,
                             candidate=digest(full.tobytes()) if full is not None else None))
            if i%1500==0:
                print("NCC inputs",i,flush=True)
    dump(WORK/"ncc.json",dict(**meta,sha=file_sha(target),n=i))


def extra_rows():
    from .benefit_data import WORK, read, check
    meta = read(WORK/"ncc.json")
    check(meta["program"]==file_sha(Path(__file__)) and meta["base"]==file_sha(WORK/"geometry.json") and
          meta["detector"]==file_sha(Path(__file__).with_name("benefit_infer.py")),"Different NCC design")
    return list(map(json.loads,checked(WORK/"ncc.jsonl",meta["sha"]).splitlines()))


def infer():
    import torch
    from .benefit_infer import (WORK, WEIGHTS, check, read, BuildingDetector, preflight, run_net,
                                cv2, parents, read_parent, crop, plans, encode)
    from .benefit_data import patch_with_native_edge, full_grid_candidate
    cv2.setNumThreads(1)
    meta = read(WORK/"inference.json")
    check(meta["setup"]["weight"]==file_sha(WEIGHTS)==WEIGHT,"Weights differ")
    net = BuildingDetector(WEIGHTS,device="cuda")
    batch = meta["setup"]["batch"]
    torch.backends.cudnn.benchmark = False
    check(net.provenance()==meta["setup"]["backend"],"Backend differs")
    cache = {}
    rows = extra_rows()
    n = 0
    seconds = 0.
    todo, images = [], []
    out = WORK/"ncc_masks.jsonl"
    with torch.inference_mode(), out.open("x",encoding="utf8") as f:
        preflight(net,batch)
        for r,z in zip(plans(),rows,strict=True):
            check(z["case"]==r["case"] and z["t1"]==r["t1"] and z["raw"]==r["inputs"]["raw"],"Case changed")
            if z["arm"] is None:
                continue
            parent = r["parent"]
            if parent not in cache:
                cache = {parent:read_parent(parents()[parent])}
            a,raw,b,x,y = crop(*cache[parent],r)
            img = (full_grid_candidate(raw,b,x,y,z["offset"]) if z["arm"]=="ncc"
                   else patch_with_native_edge(raw,z["offset"]))
            check(digest(img.tobytes())==z["candidate"] and digest(a.tobytes())==z["t1"], "Changed NCC pixels")
            images.append((a,img))
            todo.append(z)
            if len(todo)==batch:
                start = perf_counter()
                probs = run_net(net,images)
                seconds += perf_counter()-start
                for item,q in zip(todo,probs,strict=True):
                    emit(f,dict(case=item["case"],sha=item["candidate"],**encode(q,None)))
                n += len(todo)
                if n%600==0:
                    print("NCC forwards",n,round(seconds,2),flush=True)
                images,todo = [],[]
        if todo:
            start = perf_counter()
            probs = run_net(net,images)
            seconds += perf_counter()-start
            for item,q in zip(todo,probs,strict=True):
                emit(f,dict(case=item["case"],sha=item["candidate"],**encode(q,None)))
            n+=len(todo)
    check(n==sum(z["arm"] is not None for z in rows),"Missing NCC results")
    dump(WORK/"ncc_inference.json",dict(sha=file_sha(out), n=n, seconds=seconds, setup=file_sha(WORK/"inference.json"),
                                       plan=file_sha(WORK/"ncc.json")))
    print("NCC detector complete",n,round(seconds,2),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("plan","infer"))
    args=cli.parse_args()
    (extra_plan if args.stage=="plan" else infer)()
