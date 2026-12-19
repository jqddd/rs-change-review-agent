"""Private first-pass TinyCD masks for the registered M3 experiment. No LLM, no label access."""
from __future__ import annotations

import asyncio
import os
from datetime import timedelta
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .detect import WEIGHT
from .llm_admission_prepare import pair,selection
from .llm_admission_protocol import WORK as BEFORE, ROOT, body as old_body, load, write, hash_of, digest
from .llm_admission_records import LOCK as SOURCE_LOCK

WORK=ROOT/"work/m3-review-first-20261217"
REPORT=ROOT/"reports/m3-detect-then-review-20261217"
RAW=WORK/"candidates"
TOOL="rs_tinycd_detect_buildings"
COUNT=180


def source():
    # No previous predictions, decisions, annotation files or detector scores are opened.
    meta=load(BEFORE/"frozen/protocol.json")
    if (hash_of(meta)!=SOURCE_LOCK or any(digest(ROOT/p)!=h for p,h in meta["files"].items())):
        raise ValueError("Previous study inputs or measurement code changed")
    q=load(BEFORE/"frozen/queue.json")
    if (len(q)!=COUNT or hash_of(q)!=meta["queue"] or any(z["seq"]!=i or
            z["request_sha"]!=hash_of(old_body(z["features"]))for i,z in enumerate(q,1))):
        raise ValueError("Unbound public measurements")
    return q


def input_pairs():
    cv2.setNumThreads(1)
    q=source()
    jobs=selection()
    # Verify the input-only hash for each case. Never include case metadata in MCP arguments.
    bindings=load(BEFORE/"frozen/answer_key.json")
    if hash_of(bindings)!=load(BEFORE/"frozen/protocol.json")["key"]:
        raise ValueError("Different original sample list")
    for i,(job,binding) in enumerate(zip(jobs,bindings,strict=True),1):
        a,b,_=pair(job)
        key=sha256(a.tobytes()+b.tobytes()).hexdigest()
        if key!=binding["input_sha"] or binding["seq"]!=i or q[i-1]["seq"]!=i:
            raise ValueError("Unmatched source windows")
        yield i,key,a,b


def read_image(path,mask=False):
    with Image.open(path)as f:
        if f.format!="PNG" or f.size!=(256,256)or f.mode!=("L" if mask else "RGB"):
            raise ValueError("Expected native 256x256 PNG")
        a=np.asarray(f).copy()
    if mask and not np.isin(a,(0,1)).all():
        raise ValueError("Mask is not binary")
    return a


def keep_rgb(path,array):
    if not path.exists():
        with path.open("xb") as f:
            Image.fromarray(array).save(f,format="PNG")
    if not np.array_equal(read_image(path),array):
        raise ValueError("Different candidate image")


def original_mask(folder,entry):
    m=(folder/entry["file"]).resolve()
    if not m.is_relative_to(folder.resolve()) or digest(m)!=entry["sha256"]:
        raise ValueError("Unexpected candidate location or contents")
    arr=read_image(m,mask=True)
    if int(arr.sum())!=entry["changed"]:
        raise ValueError("Mask count mismatch")
    return arr


def verified_masks(i,key,a,b):
    folder=RAW/f"{i:03d}"
    masks=[]
    for view in ("direct","flip"):
        d=folder/view
        result=load(d/"receipt.json")
        if (result["seq"]!=i or result["view"]!=view or result["weight"]!=WEIGHT or
                result["pair"]!=key or result["tool"]!=TOOL):
            raise ValueError("Unmatched mask receipt")
        for name,arr in (("before",a),("after",b)):
            f=d/(name+".png")
            if (digest(f)!=result[name] or
                    not np.array_equal(read_image(f),arr if view=="direct"else arr[:,::-1])):
                raise ValueError("Input views changed")
        x=original_mask(d,result)
        masks.append(x if view=="direct"else x[:,::-1].copy())
    return masks


async def call(client,i,key,a,b,view):
    d=RAW/f"{i:03d}"/view
    d.mkdir(exist_ok=True,parents=True)
    entry=d/"receipt.json"
    if entry.exists():
        return
    args={}
    hashes={}
    for name,arr in (("before",a),("after",b)):
        path=d/(name+".png")
        keep_rgb(path,arr if view=="direct"else arr[:,::-1].copy())
        args["image_"+name]=str(path)
        hashes[name]=digest(path)
    args["output_dir"]=str(d/"private")
    msg=await client.call_tool(TOOL,arguments=args)
    data=msg.structuredContent
    if msg.isError or not isinstance(data,dict):
        raise RuntimeError("Inference failed")
    p=data["provenance"]
    if (p["weight_sha256"]!=WEIGHT or p["algorithm"]!="TinyCD" or p["device"]!="cpu"
            or any(Path(p["inputs"][name]).resolve()!=Path(args[name]).resolve()
                   for name in ("image_before","image_after"))):
        raise ValueError("Unexpected detector")
    mask=Path(next(v["path"]for v in data["artifacts"]if v["kind"]=="mask_label")).resolve()
    if not mask.is_relative_to(d):
        raise ValueError("Output escaped study")
    receipt=dict(seq=i,pair=key,**hashes,weight=WEIGHT,tool=TOOL,view=view,file=str(mask.relative_to(d)),
                 sha256=digest(mask),changed=data["diagnostics"]["changed_pixels"],
                 elapsed_seconds=data["elapsed_seconds"])
    original_mask(d,receipt)
    write(entry,receipt)


async def main():
    from mcp import ClientSession,StdioServerParameters
    from mcp.client.stdio import stdio_client
    for k in ("OPENAI_API_KEY","DEEPSEEK_API_KEY"):
        os.environ.pop(k,None)
    source()
    exe=ROOT/"mcp_services/tinycd/.venv/Scripts/python.exe"
    entry=ROOT/"mcp_services/tinycd/server.py"
    weight=ROOT/"RS-Weight/tinycd/levir_best.pth"
    if digest(weight)!=WEIGHT:
        raise RuntimeError("Different weights")
    params=StdioServerParameters(command=str(exe),args=["-B","-X","utf8",str(entry)],cwd=str(ROOT),
        env=dict(RS_WEIGHT_PATH=str(weight),RS_DEVICE="cpu",RS_NUM_THREADS="4",PYTHONUTF8="1",
                 OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1"))
    RAW.mkdir(exist_ok=True,parents=True)
    manifest=[]
    with (WORK/"private_mcp.log").open("a",encoding="utf8")as log:
        async with stdio_client(params,errlog=log)as (rd,wr):
            async with ClientSession(rd,wr,read_timeout_seconds=timedelta(seconds=150))as client:
                await client.initialize()
                if TOOL not in {t.name for t in (await client.list_tools()).tools}:
                    raise RuntimeError("No TinyCD MCP service")
                for i,key,a,b in input_pairs():
                    for view in ("direct","flip"):
                        await call(client,i,key,a,b,view)
                    direct,flip=verified_masks(i,key,a,b)
                    manifest.append(dict(seq=i,pair=key,direct=sha256(direct.tobytes()).hexdigest(),
                                         flip=sha256(flip.tobytes()).hexdigest()))
                    if i==1 or i%20==0: print("MCP candidates and flip checks",i,flush=True)
                await client.send_ping()
    if len(manifest)!=COUNT:
        raise ValueError("Missing masks")
    path=WORK/"masks.json"
    info=dict(source_lock=SOURCE_LOCK,weight=WEIGHT,service=digest(entry),items=manifest)
    if not path.exists():
        write(path,info)
    if load(path)!=info:
        raise ValueError("Changed study")
    print("Complete",len(manifest),hash_of(info))


if __name__=="__main__":
    asyncio.run(main())
