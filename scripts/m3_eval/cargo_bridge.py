"""Import the unmodified, pinned upstream selector. Keep the author checkout local."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import inspect
import sys
import json

import numpy as np
import torch
from .cargo_source import ROOT,HOME,UP,REV,REPORT,ensure,sha

HERE=Path(__file__).resolve().parent
for package in ("scene_review","mci_road"):
    sys.path.append(str(ROOT/f"mcp_services/{package}/.venv/Lib/site-packages"))
sys.path[:0]=[str(UP/"src"),str(UP)]

import cv2
import yaml


def load(path):
    return json.loads(path.read_bytes())


manifest=load(HOME/"upstream.json")
ensure(manifest["commit"]==REV,"Wrong revision")
for rel,sig in manifest["hashes"].items():
    if rel.startswith(("src/","tools/","configs/")) and rel.endswith((".py",".yaml")):
        ensure(sha(UP/rel)==sig,"Changed upstream file "+rel)

from rs_cd import p27_selector as author
from rs_cd.affine_registration import grid_points, mean_displacement
from rs_cd.affine_f1 import scoring_mask, confusion_counts
from rs_cd.dual_path import per_sample_binary_change_loss, SafeAlignmentClassifier
from tools.run_p27_selector import train_dataset
from tools.train_evaluate_safe_alignment_classifier import train_safe_alignment_classifier
from .cargo_logits import DIR,ARMS,groups,stem,freeze
from .benefit_data import KINDS,DOMAIN,WORK,digest

CFG=yaml.safe_load((UP/"configs/p27_selector.yaml").read_text(encoding="utf8"))
LOSS=yaml.safe_load((UP/"configs/p3_dinov3_convnext_tiny_frozen.yaml").read_text(encoding="utf8"))["loss"]
GRID=grid_points(256,256,17)
THRESHOLD=.5
DOMAINS=("levir","s2looking")
LAYOUT={"full":author.FEATURE_NAMES,"geo":author.REGISTRATION_FEATURES}
PROTOCOL=HERE/"cargo_protocol.md"
ensure(len(author.FEATURE_NAMES)==19 and len(author.REGISTRATION_FEATURES)==6 and
       sum(p.numel() for p in SafeAlignmentClassifier(19).parameters())==1249,"Wrong model")
ensure(LOSS==dict(bce_weight=1.,dice_weight=1.,pos_weight=2.) and CFG["seed"]==3407,"Changed recipe")
torch.set_num_threads(1)
cv2.setNumThreads(1)


def upstream_functions():
    result={}
    for f in (author.registration_features,author.task_features,author.feature_matrix,
              author.sample_weights,author.selector_split,author.calibrate_tau,
              author.selector_probability,author.choose,author.pooled_f1,train_dataset,
              train_safe_alignment_classifier,SafeAlignmentClassifier,per_sample_binary_change_loss,
              confusion_counts,scoring_mask):
        f=inspect.unwrap(f)
        rel=Path(inspect.getfile(f)).resolve().relative_to(UP.resolve()).as_posix()
        result[f.__name__]=dict(file=rel,line=inspect.getsourcelines(f)[1],sha256=sha(UP/rel))
    return result


def recipe():
    return dict(commit=REV,source=sha(HOME/"upstream.json"),protocol=sha(PROTOCOL),bridge=sha(Path(__file__)),
                feature_names=list(author.FEATURE_NAMES),loss=LOSS,detector_threshold=THRESHOLD,
                settings=sha(UP/"configs/p27_selector.yaml"),torch=str(torch.__version__),numpy=np.__version__,
                cv=cv2.__version__,yaml=yaml.__version__)


def partition(grouped):
    parts={}
    for d,num in zip(DOMAINS,(8,3),strict=True):
        fit=[]
        for p,rows in grouped.items():
            r=rows[0][0]
            ensure(all(t["domain"]==r["domain"] and t["split"]==r["split"] and t["parent"]==p for t,_ in rows),
                   "Crossing mother tile")
            if r["domain"]!=d:
                continue
            if r["split"]=="remaining":
                parts[p]="holdout"
            else:
                ensure(r["split"]=="development","Unexpected role")
                role=author.selector_split(p.split("/",1)[1],holdout=False,seed=CFG["seed"],
                                          early_stop_fraction=CFG["training_crops"]["early_stop_fraction"])
                parts[p]=role
                if role=="fit":
                    fit.append(p)
        for p in sorted(fit,key=lambda k:digest(("cargo-cal-1|"+k).encode()))[:num]:
            parts[p]="risk_calibration"
        counts=Counter(v for k,v in parts.items() if k.startswith(d+"/"))
        ensure(counts["holdout"]=={"levir":80,"s2looking":32}[d] and len(counts)==4,"Incomplete split")
    ensure(len(parts)==len(grouped)==176,"Lost parent")
    train={r["t1"] for p,rows in grouped.items() if parts[p]!="holdout" for r,z in rows}
    val={r["t1"] for p,rows in grouped.items() if parts[p]=="holdout" for r,z in rows}
    ensure(not train.intersection(val),"Identical T1 across split")
    return parts


def shard(meta,p,rows):
    f=DIR/(stem(p)+".json")
    ensure(sha(f)==meta["parents"][p],"Index digest mismatch")
    shard=load(f)
    path=f.with_suffix(".npy")
    ensure(sha(path)==shard["sha"] and shard["parent"]==p,"Logits mismatch")
    z=np.load(path,allow_pickle=False)
    ensure(z.shape==(shard["n"],256,256) and z.dtype==np.float32 and np.isfinite(z).all(),"Invalid logits")
    idx=shard["index"]
    ensure([j["case"] for j in idx]==[r["case"] for r,x in rows],"Tile mismatch")
    return idx,z


def branch_status(r,z,arm,at,back):
    if arm not in at:
        return "no_candidate"
    if arm not in back:
        return "no_reverse"
    return "ready"


def matrix(delta):
    return np.array([[1.,0.,delta[0]],[0.,1.,delta[1]]],dtype=np.float64)


def write_jsonl(path,rows):
    with path.with_suffix(".partial").open("w",encoding="utf8",newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
    path.with_suffix(".partial").replace(path)


def read_jsonl(path,sig):
    ensure(sha(path)==sig,"Digest mismatch "+str(path))
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]
