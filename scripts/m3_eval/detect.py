"""Rerun a fixed detector on unmodified and proposed native-grid pairs without seeing labels."""
from __future__ import annotations
import argparse
import base64
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from .data import ROOT, RUN, cases, read_pair, digest, file_sha, checked, dump, emit

WEIGHT = "743645b87199c96bd0c3271ae5df6f0918b3f1d84618dfb9396843ca08ee4a3e"


def make_detector(weight, device):
    if file_sha(weight) != WEIGHT:
        raise ValueError("Unexpected detector")
    from PIL import Image
    import torch
    from torchvision import transforms
    from mcp_services.tinycd.backend import BuildingDetector
    detector = BuildingDetector(weight, device=device)
    net = detector.model.model
    if net.training:
        raise RuntimeError("Detector must be in eval mode")
    transform = transforms.Compose([transforms.ToTensor(), detector.model._normalize])

    def predict(a, b):
        t = perf_counter()
        with torch.inference_mode():
            inputs = [transform(Image.fromarray(x)).unsqueeze(0).to(detector.device) for x in (a,b)]
            p = net(*inputs)[0,0].cpu().numpy()
        if not np.isfinite(p).all() or p.shape != (256,256):
            raise ValueError("Invalid detector result")
        return p > .5, (perf_counter() - t)*1000

    return predict, dict(weight=WEIGHT,threshold=.5,torch=str(torch.__version__),
                         device=str(detector.device),gpu=torch.cuda.get_device_name(0) if device=="cuda" else None)


def decode(s):
    bits=np.frombuffer(base64.b64decode(s,validate=True),dtype=np.uint8)
    if bits.size!=8192:
        raise ValueError("Mask length mismatch")
    return np.unpackbits(bits).astype(bool).reshape(256,256)


def predictions(folder):
    meta=json.loads((folder/"done.json").read_bytes())
    data=checked(folder/"masks.jsonl",meta["sha256"])
    rows=list(map(json.loads,data.splitlines()))
    if meta["weight"]!=WEIGHT or len(rows)!=meta["count"] or meta["threshold"]!=.5:
        raise ValueError("Invalid model run")
    return rows


def run(args):
    if args.local_cv:
        import torch
        sys.path.append(str(ROOT/"mcp_services/scene_review/.venv/Lib/site-packages"))
    import cv2
    cv2.setNumThreads(1)
    from algorithms.registration.motion import apply_translation

    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    plan={}
    if args.plan:
        plan=json.loads(args.plan.read_bytes())
    requests=[r for r in cases() if r["suite"]=="main" and (not args.plan or r["id"] in plan)]
    if args.plan and set(plan)!={r["id"] for r in requests}:
        raise ValueError("Unknown detector target")
    if args.limit:
        requests=requests[:args.limit]
    predict, meta=make_detector(args.weight,args.device)
    print("loaded",meta,len(requests),flush=True)
    for _ in range(4):
        im=np.zeros((256,256,3),np.uint8)
        predict(im,im)
    meta.update(cv2=cv2.__version__,program=file_sha(Path(__file__)),
                request_digest=digest("".join(r["sha256"] for r in requests).encode()),
                plan=file_sha(args.plan) if args.plan else None)
    count=0
    t0=perf_counter()
    with (out/"masks.jsonl").open("x",encoding="utf8") as f:
        for i,r in enumerate(requests):
            a,b,x,y=read_pair(r,border=True)
            proposals=plan[r["id"]] if args.plan else {"raw":[0,0]}
            native=b[y:y+256,x:x+256]
            seen={}
            for method,offset in proposals.items():
                second=apply_translation(b,x,y,offset)
                if second is None:
                    raise ValueError("Correction without full support")
                key=digest(second.tobytes())
                if args.plan and np.array_equal(second,native):
                    raise ValueError("Correction mapped to same raster, share the raw measurement")
                if key not in seen:
                    seen[key]=dict(methods=[],offsets=[],image=second)
                seen[key]["methods"].append(method)
                seen[key]["offsets"].append(offset)
            for key,item in seen.items():
                mask,ms=predict(a,item.pop("image"))
                bits=base64.b64encode(np.packbits(mask).tobytes()).decode("ascii")
                emit(f,dict(id=r["id"],input=r["sha256"],image=key,mask=bits,ms=ms,**item))
                count+=1
            if i%250==0:
                f.flush()
                print(i+1,count,round(perf_counter()-t0,2),flush=True)
    dump(out/"done.json",dict(**meta,count=count,sha256=file_sha(out/"masks.jsonl"),
                              elapsed=perf_counter()-t0,windows=len(requests)))
    print("finished",len(predictions(out)),"masks",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weight",type=Path,default=ROOT/"RS-Weight/tinycd/levir_best.pth")
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    cli.add_argument("--local-cv",action="store_true")
    cli.add_argument("--plan",type=Path,help="Frozen per-method proposals, or raw if absent")
    cli.add_argument("--out",type=Path,default=RUN/"tinycd/raw")
    cli.add_argument("--limit",type=int)
    run(cli.parse_args())
