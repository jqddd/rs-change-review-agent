"""Fixed, paired registration-benefit audit. Read RGB only in the geometry and inference stages."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from io import BytesIO
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from algorithms.registration.inference import PairRegistrar
from algorithms.registration.m3_post_followup import full_grid_candidate
from .data import MAIN, ROOT, checked, digest, dump, emit, file_sha
from .detect import WEIGHT

HERE = Path(__file__).parent
WORK = ROOT / "work/m3-benefit-20261218"
REPORT = ROOT / "reports/m3-benefit-20261218"
OLD72 = ROOT / "reports/m3-detect-then-review-20261217/natural.csv"
SOURCE_SHA = "bfe46e28069075ec8785c0260979b99e0a18025ae8406321ec149178912b9aef"
REG_SHA = "804141293c367357f1ffaeff97958525ca253a88fa69d3ce2282d5b91f6caa03"
KINDS = ("native", "shift2", "shift6", "shift10", "local8")
LIMIT = 12.15
CORE = np.s_[32:224, 32:224]
DOMAIN = {"levir": "LEVIR-CD", "s2looking": "S2Looking", "whu": "WHU-CD"}
METHODS = ("m3", "phase")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(p):
    return json.loads(p.read_bytes())


def source():
    rows = defaultdict(list)
    for r in map(json.loads, checked(MAIN/"inputs.jsonl", SOURCE_SHA).splitlines()):
        if r["shift"] == 0:
            # Explicitly discard all old diagnostic fields in the historical manifest.
            key = r["domain"] + "/" + r["parent"]
            rows[key].append({k:r[k] for k in ("domain","parent","key","x","y","label","parents","split","shape")})
    check(len(rows) == 920 and sum(map(len,rows.values())) == 2840, "Unexpected source list")
    for items in rows.values():
        for k in ("parents","label","shape","split"):
            check(all(i[k] == items[0][k] for i in items), "Inconsistent parent")
    return dict(rows)


@lru_cache(maxsize=1)
def parents():
    return source()


def read_parent(items):
    r = items[0]
    folder = Path(r["label"]).parent.resolve()
    check(folder.is_relative_to((ROOT/"RS-Dataset").resolve()), "Unexpected source")
    images = []
    for v in ("before", "after"):
        f = folder / (r["parent"] + "-" + v + ".png")
        with Image.open(BytesIO(checked(f, r["parents"][v]))) as im:
            check(im.mode == "RGB" and list(im.size) == r["shape"] and im.getexif().get(274,1)==1, "Invalid RGB")
            images.append(np.asarray(im).copy())
    return images


def design(parent, items):
    d = items[0]["domain"]
    shared = dict(parent=parent, domain=d, split=items[0]["split"])
    if d != "whu":
        check(items[0]["shape"]==[1024,1024], "Insufficient real margins")
        base = [dict(**shared, x=x, y=y, anchor=f"{d}-{items[0]['parent']}-{x}-{y}")
                for y in (128,384,640) for x in (128,384,640)]
        ranked = sorted(g["anchor"] for g in base)
        ranked.sort(key=lambda s:digest(("benefit-mix1:"+s).encode()))
        for g in base:
            code = bytes.fromhex(digest(("benefit-dir1:"+g["anchor"]).encode()))
            vx,vy = ((1,0),(-1,0),(0,1),(0,-1))[code[0] % 4]
            quadrant = [(64,192)[code[i]%2] for i in (1,2)]
            mixed = ("native","shift2","shift10")[ranked.index(g["anchor"])//3]
            for kind,mag in zip(KINDS,(0,2,6,10,8),strict=True):
                yield dict(**g, suite="grid", kind=kind, mixed=kind==mixed, case=g["anchor"]+"-"+kind,
                           dx=mag*vx, dy=mag*vy, local=quadrant if kind=="local8" else None)
    for j in items:
        yield dict(**shared, x=j["x"], y=j["y"], anchor=j["key"], case=j["key"],
                   suite="old", kind="native", mixed=False, dx=0, dy=0, local=None)


def crop(a,b,r):
    """T2 displacement d means that the same pixel is at x+d. No added margins from T1."""
    x,y = r["x"],r["y"]
    dx,dy = r["dx"],r["dy"]
    before = a[y:y+256,x:x+256].copy()
    if r["local"] is None:
        u,v = x-dx,y-dy
        parent = b
    else:
        left,top = x-32,y-32
        part = b[top:top+320,left:left+320]
        check(part.shape == (320,320,3), "Missing local margin")
        py,px = np.mgrid[:320,:320].astype(np.float32)
        cx,cy = r["local"]
        def falloff(z):
            return (.5+.5*np.cos(np.pi*np.clip((np.abs(z)-32)/14,0,1)))
        blend = falloff(px-cx-32)*falloff(py-cy-32)
        sx,sy = px-dx*blend,py-dy*blend
        check(min(sx.min(),sy.min()) >= 0 and max(sx.max(),sy.max()) <= 319, "Outside local support")
        parent = cv2.remap(part,sx,sy,cv2.INTER_LINEAR)
        u=v=32
        check(np.array_equal(parent[cy:cy+65,cx:cx+65],part[cy-dy:cy+65-dy,cx-dx:cx+65-dx]),
              "Local offset direction")
    raw = parent[v:v+256,u:u+256].copy()
    check(before.shape == raw.shape == (256,256,3) and min(u,v)>=0, "Invalid input")
    if r["kind"].startswith("shift"):
        check(np.array_equal(full_grid_candidate(raw,parent,u,v,[dx,dy]),b[y:y+256,x:x+256]),
              "Injected shift not exactly reversible")
    return before,raw,parent,u,v


def bounded(offset):
    return offset is not None and np.isfinite(offset).all() and 0 < hypot(*offset) <= LIMIT


def patch_with_native_edge(raw, offset):
    """Edge sensitivity analysis only: never call this a fully registered result."""
    gy,gx = np.mgrid[:256,:256].astype(np.float32)
    x,y = gx+offset[0],gy+offset[1]
    valid = (x>=0)&(y>=0)&(x<=255)&(y<=255)
    check(valid[CORE].all(), "Core lacks support")
    full = raw.copy()
    remapped = cv2.remap(raw,x,y,cv2.INTER_LINEAR)
    full[valid] = remapped[valid]
    return full


def branches(inputs, r):
    """Return native/fully supported corrections and distinct sensitivity probes."""
    _,raw,b,x,y = inputs
    frames = {"raw": raw}
    for arm in METHODS:
        off = r[arm]
        if not bounded(off):
            continue
        full = full_grid_candidate(raw,b,x,y,off)
        if full is not None:
            frames[arm] = full
        elif r["suite"] == "grid":
            raise ValueError("Main cohort must have genuine margins")
        if r["suite"]=="old" and arm=="m3":
            edge = patch_with_native_edge(raw,off)
            if full is not None:
                # Floating point remap coordinates from a 1024 tile can round at
                # different interpolation bins. Isolate the edge test by using
                # the full candidate wherever it is valid on the native input.
                gy,gx = np.mgrid[:256,:256]
                xx,yy = gx+off[0],gy+off[1]
                valid = (xx>=0)&(yy>=0)&(xx<=255)&(yy<=255)
                edge[valid] = full[valid]
            frames["edge"] = edge
    return frames


def measure(engine, folder, before, after):
    pa,pb = folder/"first.png",folder/"second.png"
    for path,image in ((pa,before),(pb,after)):
        Image.fromarray(image).save(path,compress_level=0)
    start = perf_counter()
    p = engine.register(pa,pb)
    ms = (perf_counter()-start)*1000
    info = p["diagnostics"]
    candidates = dict(m3=None,phase=info.get("phase_shift_reference_to_moving_px"))
    if p["status"]=="registered":
        candidates["m3"] = [float(line[2]) for line in p["transform"]["sampling_matrix_reference_to_moving"]]
    return dict(**candidates, status=p["status"], reason=p["reason"], response=info.get("phase_response"),
                corr_gain=info.get("correlation_gain"), registration_ms=ms)


def process(entry):
    parent,items = entry
    a,b = read_parent(items)
    engine = PairRegistrar()
    results = []
    with TemporaryDirectory(dir=WORK) as tmp:
        for r in design(parent, items):
            inp = crop(a,b,r)
            before,raw = inp[:2]
            r.update(measure(engine,Path(tmp),before,raw))
            r["t1"] = digest(before.tobytes())
            r["inputs"] = {k:digest(v.tobytes()) for k,v in branches(inp,r).items()}
            results.append(r)
    return results


def fingerprints():
    paths = [Path(__file__), HERE/"benefit_protocol.md", HERE/"detect.py", HERE/"data.py",
             ROOT/"algorithms/registration/inference.py",ROOT/"algorithms/registration/m3_post_followup.py",
             ROOT/"algorithms/registration/motion.py",ROOT/"algorithms/tinycd/inference.py",
             ROOT/"mcp_services/tinycd/backend.py"]
    return {p.relative_to(ROOT).as_posix():file_sha(p) for p in paths}


def geometry(workers):
    cv2.setNumThreads(1)
    src = source()
    WORK.mkdir(exist_ok=True, parents=True)
    meta = dict(files=fingerprints(), source=SOURCE_SHA, weights=WEIGHT, cv=cv2.__version__,
                registrar=asdict(PairRegistrar().config), max_offset=LIMIT)
    check(meta["files"]["algorithms/registration/inference.py"]==REG_SHA, "Registration backend changed")
    check(file_sha(ROOT/"RS-Weight/tinycd/levir_best.pth")==WEIGHT, "Unexpected model file")
    if (WORK/"design.json").exists():
        check(read(WORK/"design.json")==meta,"Different frozen design")
    else:
        dump(WORK/"design.json",meta)
    start = perf_counter()
    shards = WORK/"parents"
    shards.mkdir(exist_ok=True)
    def shard(entry):
        name = digest(entry[0].encode())
        file = shards/(name+".json")
        if not file.exists():
            tmp = file.with_suffix(".staging")
            tmp.write_text(json.dumps(process(entry),allow_nan=False),encoding="utf8")
            tmp.replace(file)
        rows = read(file)
        check([g["case"] for g in rows] == [g["case"] for g in design(*entry)], "Unexpected geometry shard")
        return rows
    combined = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,rows in enumerate(pool.map(shard, src.items()),1):
            combined.extend(rows)
            if i % 25 == 0:
                print("parents", i, "cases",len(combined),"seconds", round(perf_counter()-start,1),flush=True)
    check(len(combined)==len({r["case"] for r in combined})==10760, "Missing or duplicate cases")
    check(sum(r["mixed"] for r in combined)==1584, "Mixed cohort")
    out = WORK/"geometry.jsonl"
    with out.open("x",encoding="utf8") as fp:
        for row in combined:
            emit(fp,row)
    dump(WORK/"geometry.json",dict(n=len(combined),sha=file_sha(out),protocol=file_sha(WORK/"design.json")))
    print("Geometry complete",Counter(r["status"] for r in combined),flush=True)


def plans():
    meta = read(WORK/"geometry.json")
    design_path = WORK/"design.json"
    check(meta["protocol"] == file_sha(design_path) and read(design_path)["files"]==fingerprints(),
          "Frozen program mismatch")
    rows = list(map(json.loads,checked(WORK/"geometry.jsonl",meta["sha"]).splitlines()))
    check(len(rows)==meta["n"]==10760, "Incomplete plan")
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=6)
    cli.add_argument("--probe",action="store_true")
    args = cli.parse_args()
    if args.probe:
        WORK.mkdir(exist_ok=True,parents=True)
        cv2.setNumThreads(1)
        for i in range(3):
            entry = next(x for x in source().items() if x[0].startswith(tuple(DOMAIN)[i]+"/"))
            print(entry[0],len(process(entry)),flush=True)
    else:
        geometry(args.workers)
