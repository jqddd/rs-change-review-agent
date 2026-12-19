"""Offline paired M3 audit. Run prepare in scene_review, score in tinycd.

No references or labels enter the geometric gates. B is a fixed, integer
global-phase registration baseline on the T1 grid, never a release path.
"""

from __future__ import annotations
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
WEIGHT = "743645b87199c96bd0c3271ae5df6f0918b3f1d84618dfb9396843ca08ee4a3e"


def fixed(a, b, x, y):
    import cv2
    from algorithms.registration.structural import gray, MAX_SHIFT
    from algorithms.registration.landmarks import _phase

    def highpass(rgb):
        plane = gray(rgb)
        return plane - cv2.GaussianBlur(plane, (0, 0), 3)

    p = _phase(highpass(a[y : y + 256, x : x + 256]), highpass(b[y : y + 256, x : x + 256]))
    u, v = round(p["dx"]), round(p["dy"])
    if p["response"] <= 0 or np.hypot(u, v) > MAX_SHIFT:
        return "no_bounded_peak", None, (u, v)
    if min(x + u, y + v) < 0 or y + v + 256 > b.shape[0] or x + u + 256 > b.shape[1]:
        return "missing_border", None, (u, v)
    return "shift" if u or v else "zero", b[y + v : y + v + 256, x + u : x + u + 256], (u, v)


def run_parent(out, job):
    from algorithms.registration.target import load_rgb, evaluate, propose

    domain, rec, coords, split = job
    first, second = [load_rgb(Path(rec["files"][k]), rec["sha256"][k])[0] for k in ("before", "after")]
    h, w = first.shape[:2]
    rows = []
    for x, y in coords:
        interior = domain == "levir" and x in (256, 512) and y in (256, 512)
        for shift in (0, 6, -6) if interior else (0,):
            left, end = max(shift, 0), w + min(shift, 0)
            a, b = first[:, left:end], second[:, left - shift : end - shift]
            u = x - left
            imgs = dict(t1=a[y : y + 256, u : u + 256], A=b[y : y + 256, u : u + 256])
            if not np.array_equal(imgs["A"], second[y : y + 256, x - shift : x - shift + 256]):
                raise ValueError("Wrong sign on injected shift")
            t = perf_counter()
            state, candidate, delta = fixed(a, b, u, y)
            b_ms = 1000 * (perf_counter() - t)
            if candidate is not None:
                imgs["B"] = candidate
            t = perf_counter()
            evidence, chosen = evaluate(a, b, u, y, allow_repair=True)
            c_ms = 1000 * (perf_counter() - t)
            initial = evidence["initial"]
            if chosen is not None:
                if not np.array_equal(chosen[0], imgs["t1"]):
                    raise ValueError("T1 grid moved")
                imgs["C"] = chosen[1]
            if not evidence["accepted"] and "recheck" in evidence:
                # Measure rejected proposals offline too. Never deliver them.
                _, rejected = propose(b, u, y, initial["phase"], initial["rigid"])
                if rejected is None:
                    raise ValueError("Missing rejected proposal")
                imgs["rejected"] = rejected
            uid = rec["id"] + (f"-x{x}-y{y}" if domain == "levir" else "")
            key = f"{domain}_{uid}_{shift}"
            if Path(key).name != key:
                raise ValueError("Unsafe identifier")
            path = out / "inputs" / (key + ".npz")
            with path.open("xb") as f:
                np.savez(f, **imgs)
            proof = out / "evidence" / (key + ".json")
            proof.write_text(
                json.dumps(evidence, allow_nan=False, separators=(",", ":")), encoding="utf8"
            )
            rows.append(
                dict(
                    key=key,
                    domain=domain,
                    id=uid,
                    parent=rec["id"],
                    x=x,
                    y=y,
                    split=split,
                    shift=shift,
                    raw=initial["status"],
                    reason=evidence["reason"],
                    accepted=evidence["accepted"],
                    repaired=evidence["repaired"],
                    B_state=state,
                    B_dx=delta[0],
                    B_dy=delta[1],
                    B_geo_ms=b_ms,
                    C_geo_ms=c_ms,
                    input_hash=sha256(path.read_bytes()).hexdigest(),
                    proof_hash=sha256(proof.read_bytes()).hexdigest(),
                    label=rec["files"]["label"],
                    label_sha=rec["sha256"]["label"],
                    shape=[h, w],
                    parents=rec["sha256"],
                )
            )
    return rows


def prepare(out, args):
    import cv2
    from scripts.evaluate_scene_m3_recovery import groups

    cv2.setNumThreads(1)
    out.mkdir(parents=True)
    for sub in ("inputs", "evidence"):
        (out / sub).mkdir()
    data = list(groups(args.dataset_root))
    count = 0
    with (out / "inputs.jsonl").open("x", encoding="utf8") as f, ThreadPoolExecutor(
        args.workers
    ) as pool:
        for i, batch in enumerate(pool.map(lambda job: run_parent(out, job), data)):
            for r in batch:
                f.write(json.dumps(r) + "\n")
                count += 1
            f.flush()
            if i % 40 == 0:
                print(i + 1, "parents", count, "requests", flush=True)
    if count != 3864:
        raise ValueError(f"Expected 2840 natural and 1024 shifted windows, got {count}")
    (out / "prepared.json").write_text(
        json.dumps(
            dict(
                count=count,
                cv2=cv2.__version__,
                numpy=np.__version__,
                input_sha256=sha256((out / "inputs.jsonl").read_bytes()).hexdigest(),
                workers=args.workers,
            )
        ),
        encoding="utf8",
    )


def score(out, args):
    import torch
    from torchvision import transforms
    from mcp_services.tinycd.backend import BuildingDetector

    checkpoint = sha256(args.weight.read_bytes()).hexdigest()
    if checkpoint != WEIGHT:
        raise ValueError("Unknown detector weights")
    meta = json.loads((out / "prepared.json").read_bytes())
    src = (out / "inputs.jsonl").read_bytes()
    if sha256(src).hexdigest() != meta["input_sha256"]:
        raise ValueError("Changed input manifest")
    model = BuildingDetector(args.weight, device=args.device)
    normalize = transforms.Compose([transforms.ToTensor(), model.model._normalize])

    def predict(first, second):
        t = perf_counter()
        inputs = [normalize(Image.fromarray(im)).unsqueeze(0).to(model.device) for im in (first, second)]
        with torch.inference_mode():
            probs = model.model.model(*inputs)[0, 0].cpu().numpy()
        if probs.shape != (256, 256) or not np.isfinite(probs).all():
            raise ValueError("Bad model output")
        mask = probs > 0.5
        return mask, 1000 * (perf_counter() - t)

    for _ in range(4):
        warm = np.zeros((256, 256, 3), np.uint8)
        predict(warm, warm)
    data = [json.loads(r) for r in src.splitlines()]
    records = []
    masks = out / "masks"
    masks.mkdir()
    with (out / "scores.jsonl").open("x", encoding="utf8") as f:
        for i, row in enumerate(data):
            key = row["key"]
            buf = (out / "inputs" / (key + ".npz")).read_bytes()
            if sha256(buf).hexdigest() != row["input_hash"]:
                raise ValueError("Image changed")
            with np.load(BytesIO(buf), allow_pickle=False) as datafile:
                imgs = {k: datafile[k] for k in datafile.files}
            choices = [k for k in ("A", "B", "C", "rejected") if k in imgs]
            if i % 2:
                choices.reverse()
            pred = {k: predict(imgs["t1"], imgs[k]) for k in choices}
            # Label access begins only after all predictions for this request.
            buf = Path(row["label"]).read_bytes()
            if sha256(buf).hexdigest() != row["label_sha"]:
                raise ValueError("Label changed")
            with Image.open(BytesIO(buf)) as im:
                label = np.asarray(im.convert("L"))
            # Original LEVIR-CD labels contain a few 156 and 254 values.
            # Apply the same nonzero mapping as the official baseline audit.
            allowed = (0, 156, 254, 255) if row["domain"] == "levir" else (0, 1)
            if list(label.shape) != row["shape"] or not np.isin(label, allowed).all():
                raise ValueError("Label grid or encoding changed")
            x, y = row["x"], row["y"]
            gt = label[y : y + 256, x : x + 256] > 0
            s = {k: v for k, v in row.items() if k not in ("parents", "label", "shape")}
            s["fg"] = int(gt.sum())
            for k, (mask, ms) in pred.items():
                tp, fp, fn = map(lambda z: int(z.sum()), (mask & gt, mask & ~gt, ~mask & gt))
                s.update({k + "_tp": tp, k + "_fp": fp, k + "_fn": fn, k + "_model_ms": ms})
            path = masks / (key + ".npz")
            with path.open("xb") as m:
                np.savez_compressed(m, **{k: v[0] for k, v in pred.items()})
            s["mask_hash"] = sha256(path.read_bytes()).hexdigest()
            records.append(s)
            f.write(json.dumps(s, allow_nan=False) + "\n")
            if i % 100 == 0:
                f.flush()
                print(i + 1, "requests scored", flush=True)
    with (out / "scores.csv").open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(set().union(*records)))
        writer.writeheader()
        writer.writerows(records)
    meta.update(
        weight=checkpoint,
        device=str(model.device),
        provenance=model.provenance(),
        score_hash=sha256((out / "scores.jsonl").read_bytes()).hexdigest(),
    )
    (out / "scored.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=["prepare", "score"])
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--dataset-root", type=Path, default=ROOT / "RS-Dataset")
    cli.add_argument("--weight", type=Path, default=ROOT / "RS-Weight/tinycd/levir_best.pth")
    cli.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    (prepare if args.step == "prepare" else score)(args.out, args)
