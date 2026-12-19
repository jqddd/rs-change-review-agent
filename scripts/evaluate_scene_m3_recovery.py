"""Local three-domain M3 evaluation with held-out parents and controlled geometry.

No evaluation label is loaded in the geometric decision. Positive/negative
strata are computed after the decision on the unchanged T1 target.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from algorithms.registration.structural import IMPLEMENTATION
from algorithms.registration.target import evaluate, load_rgb

DATA = {
    "levir": "LEVIR-CD/official-test-manifest.json",
    "s2looking": "S2Looking/annotated-test-48/manifest.json",
    "whu": "WHU-CD/annotated-test-744/manifest.json",
}


def groups(root):
    dev = {s.split("-x")[0] for s in (ROOT / "mcp_services/evaluations/scene_m3_levir_ids.txt").read_text().splitlines()}
    for name, manifest in DATA.items():
        doc = json.loads((root / manifest).read_text("utf-8-sig"))
        for index, row in enumerate(doc.get("samples", doc.get("pairs"))):
            if name == "levir":
                coords = [(x, y) for y in range(0, 1024, 256) for x in range(0, 1024, 256)]
                seen = row["id"] in dev
            elif name == "s2looking":
                coords = [(384, 384)]
                seen = index < 16
            else:
                coords = [(0, 0)]
                seen = index < 64
            yield (name, row, coords, "development" if seen else "remaining")


def checked_decision(report, classify):
    if not classify:
        return
    for stage in ("initial", "recheck"):
        if stage not in report:
            continue
        check = report[stage]
        status, _ = classify(check["phase"], check["rigid"])
        expected = {"aligned": "verified", "refused": "conflict"}.get(check["status"], check["status"])
        if status.value != expected:
            raise AssertionError(f"Adapter disagreement: {status.value} != {expected}")


def measure(a, b, x, y, classify):
    start = time.perf_counter()
    report, pair = evaluate(a, b, x, y, allow_repair=True)
    elapsed = time.perf_counter() - start
    checked_decision(report, classify)
    phase, rigid = (report["initial"][k] for k in ("phase", "rigid"))
    final = report.get("recheck", report["initial"])["rigid"]
    offset = report.get("repair", {}).get("sampling_offset")
    if report["accepted"] and (pair is None or pair[0].shape != (256, 256, 3)
                               or not np.array_equal(pair[0], a[y:y+256, x:x+256])):
        raise AssertionError("T1 grid changed")
    return dict(raw=report["initial"]["status"], phase=phase["status"], rigid=rigid["status"],
                landmarks=rigid["landmark_source"], anchors=len(rigid["anchors"]),
                raw_reason=rigid["reason"], attempted="recheck" in report,
                final=report["status"], accepted=report["accepted"], repaired=report["repaired"],
                dx=offset[0] if offset else None, dy=offset[1] if offset else None,
                reason=report["reason"], final_anchors=len(final["anchors"]),
                max_residual=max(final.get("residuals", []), default=None),
                max_corner=max(final.get("corner_displacements", []), default=None),
                seconds=round(elapsed, 5))


def natural(job, classify):
    dataset, row, coords, split = job
    a, b = [load_rgb(Path(row["files"][k]), row["sha256"][k])[0] for k in ("before", "after")]
    results = []
    for x, y in coords:
        i = row["id"] + (f"-x{x}-y{y}" if dataset == "levir" else "")
        results.append(dict(dataset=dataset, split=split, id=i, parent=row["id"], x=x, y=y,
                            **measure(a, b, x, y, classify)))
    data = Path(row["files"]["label"]).read_bytes()
    if sha256(data).hexdigest() != row["sha256"]["label"]:
        raise ValueError("Label changed")
    with Image.open(BytesIO(data)) as im:
        if im.size != a.shape[1::-1]:
            raise ValueError("Label grid mismatch")
        label = np.asarray(im.convert("L"))
        for result, (x, y) in zip(results, coords):
            result["label_positive_pixels"] = int((label[y:y+256, x:x+256] > 0).sum())
    return results


def panel(job, classify):
    """Replay fixed 256px targets from the frozen building-balanced study."""
    root, row = job
    x, y, x2, y2 = row["box"]
    if (x2-x, y2-y) != (256, 256):
        raise ValueError("Unexpected target size")
    parents = []
    for key in ("before", "after"):
        tile = load_rgb(root/row["files"][key], row["sha256"][key])[0]
        if row["parents"]:
            parent = load_rgb(root/row["parents"][key], row["parent_sha256"][key])[0]
        else:
            parent = tile
        if not np.array_equal(parent[y:y2, x:x2], tile):
            raise ValueError("Study tile does not match its declared parent")
        parents.append(parent)
    result = measure(*parents, x, y, classify)
    data = (root/row["files"]["label"]).read_bytes()
    if sha256(data).hexdigest() != row["sha256"]["label"]:
        raise ValueError("Label changed")
    with Image.open(BytesIO(data)) as im:
        if im.size != (256, 256):
            raise ValueError("Label size mismatch")
        positive = int((np.asarray(im.convert("L")) > 0).sum())
    return [dict(dataset=row["domain"], split="balanced", id=row["uid"], parent=row["source"],
                 x=x, y=y, **result, label_positive_pixels=positive)]


def control(job, classify):
    dataset, row, other = job
    def before(sample):
        return load_rgb(Path(sample["files"]["before"]), sample["sha256"]["before"])[0]
    a, different = before(row), before(other)
    x = y = (a.shape[0]-256)//2
    rng = np.random.default_rng(int(row["sha256"]["before"][:8], 16))
    photo = np.clip(.72*a+30, 0, 255).round().astype(np.uint8)
    change = photo.copy()
    change[y+72:y+149, x+94:x+172] = [186, 138, 119]
    local = a.copy()
    local[y:y+128, x:x+128] = np.roll(a, (0, 4), axis=(0, 1))[y:y+128, x:x+128]
    rotate = cv2.warpAffine(a, cv2.getRotationMatrix2D((x+128, y+128), 2, 1),
                            a.shape[1::-1], borderMode=cv2.BORDER_REFLECT_101)
    periodic = np.tile(a[:32, :32], (a.shape[0]//32, a.shape[1]//32, 1))
    blank = np.full_like(a, 77)
    random_offset = rng.integers(-7, 8, size=2)
    if np.linalg.norm(random_offset) < 2:
        random_offset[0] = 5
    def cases():
        yield "identity", a, a, (0, 0)
        yield "exposure", a, photo, (0, 0)
        yield "occlusion", a, change, (0, 0)
        yield "boundary", a, np.roll(a, 1, axis=1), (1, 0)
        for key, (dx, dy) in (("diagonal", (1, -1)), ("left", (-2, 0)), ("right_down", (4, 3)),
                              ("large", (24, -8)), ("random_shift", random_offset)):
            yield key, a, np.roll(a, (dy, dx), axis=(0, 1)), (int(dx), int(dy))
        yield "shift_and_change", a, np.roll(change, (-3, 4), axis=(0, 1)), (4, -3)
        for size in (32, 48, 64, 96, 128):
            u, v = map(int, rng.integers(0, 257-size, size=2))
            selection = np.s_[y+v:y+v+size, x+u:x+u+size]
            moved = photo.copy()
            moved[selection] = np.roll(photo, (-2, 5), axis=(0, 1))[selection]
            yield f"local_{size}", a, moved, None
        for key, angle, scale, dx in (("rotation_small", .5, 1., 0), ("scale", 0, 1.01, 0),
                                      ("subpixel", 0, 1., 1.125)):
            matrix = cv2.getRotationMatrix2D((x+128, y+128), angle, scale)
            matrix[0, 2] += dx
            distorted = cv2.warpAffine(a, matrix, a.shape[1::-1], borderMode=cv2.BORDER_REFLECT_101)
            yield key, a, distorted, (dx, 0) if key == "subpixel" else None
        for key, p, q in (("rotation", a, rotate), ("quadrant", a, local),
                          ("unrelated", a, different), ("periodic", periodic, periodic), ("constant", blank, blank)):
            yield key, p, q, None
    records = []
    for key, p, q, offset in cases():
        result = measure(p, q, x, y, classify)
        displaced = offset is not None and np.linalg.norm(offset) > 1
        estimated = [result["dx"], result["dy"]] if result["repaired"] else [0, 0]
        error = float(np.linalg.norm(np.subtract(estimated, offset))) if offset is not None else None
        false_raw = result["raw"] == "aligned" and (offset is None or displaced)
        bad_accept = result["accepted"] and (offset is None or error > 1)
        records.append(dict(dataset=dataset, id=row["id"], case=key, x=x, y=y, **result,
                            true_dx=offset[0] if offset else None, true_dy=offset[1] if offset else None,
                            error_px=error, false_raw=bool(false_raw), bad_accept=bool(bad_accept)))
    return records


def summary(rows, controls):
    result = defaultdict(Counter)
    for r in rows:
        keys = (["controls/"+r["case"], r["dataset"]+"/"+r["case"]] if controls
                else ["all", r["dataset"], r["split"], r["dataset"]+"/"+r["split"]])
        for key in keys:
            count = result[key]
            count["total"] += 1
            count["raw_"+r["raw"]] += 1
            for flag in (["attempted", "accepted", "repaired"] + (["bad_accept", "false_raw"] if controls else [])):
                count[flag] += int(r[flag])
            if not controls:
                positive = r["label_positive_pixels"] > 0
                count["positive"] += int(positive)
                count["accepted_positive"] += int(positive and r["accepted"])
                count["border_stop"] += int(r["reason"] == "missing_real_border_pixels")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT/"RS-Dataset")
    parser.add_argument("--scene-root", type=Path, help="RSPi checkout for exact native-status comparison")
    parser.add_argument("--split", choices=["all", "development", "remaining"], default="all")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--balanced-study", type=Path, help="Frozen building-balanced v1 study.json")
    parser.add_argument("--controls-per-domain", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    classify = None
    if args.scene_root:
        sys.path.insert(0, str(args.scene_root.resolve()))
        from agent_framework.scene_measurement import _classify
        classify = _classify
    cv2.setNumThreads(1)
    if args.balanced_study:
        if args.controls or args.split != "all":
            parser.error("The balanced panel has its own fixed test split")
        data = args.balanced_study.read_bytes()
        freeze = json.loads(args.balanced_study.with_name("freeze.json").read_bytes())
        if sha256(data).hexdigest() != freeze["study_sha256"]:
            raise ValueError("Frozen study changed")
        tasks = [((args.dataset_root/"building-balanced-v1").resolve(), sample)
                 for sample in json.loads(data)["samples"]
                 if sample["role"] == "test" and sample["domain"] in DATA]
        if Counter(s["domain"] for _, s in tasks) != {k: 32 for k in DATA}:
            raise ValueError("Expected three domains with 32 test windows each")
    else:
        tasks = [j for j in groups(args.dataset_root) if args.split in ("all", j[-1])]
    if args.controls:
        if args.controls_per_domain < 2:
            parser.error("At least two parents are required per domain")
        controls = []
        for dataset in DATA:
            chosen = [s for name, s, _, _ in tasks if name == dataset][:args.controls_per_domain]
            if len(chosen) < 2:
                raise ValueError("Need distinct negative-control parents")
            controls.extend((dataset, s, chosen[i-1]) for i, s in enumerate(chosen))
        tasks = controls
    args.out.mkdir(exist_ok=False, parents=True)
    runner = control if args.controls else panel if args.balanced_study else natural
    results = []
    with (args.out/"cases.csv").open("x", newline="", encoding="utf8") as stream, ThreadPoolExecutor(args.workers) as pool:
        for i, batch in enumerate(pool.map(lambda job: runner(job, classify), tasks)):
            if not results:
                writer = csv.DictWriter(stream, fieldnames=batch[0].keys())
                writer.writeheader()
            results.extend(batch)
            writer.writerows(batch)
            stream.flush()
            if i % 20 == 0:
                print(f"{i+1}/{len(tasks)} parents, {len(results)} targets", flush=True)
    counts = summary(results, args.controls)
    document = dict(method=IMPLEMENTATION, scene_checked=bool(classify), split=args.split,
                    controls=args.controls, counts=counts)
    if args.balanced_study:
        document["balanced_study_sha256"] = freeze["study_sha256"]
    (args.out/"summary.json").write_text(json.dumps(document, indent=2), encoding="utf8")
    print({k: dict(v) for k, v in counts.items() if "/" not in k or k.startswith("controls/")})
    if any(r.get("bad_accept") or r.get("false_raw") for r in results):
        raise SystemExit("Unexpected geometry acceptance; review cases.csv")


if __name__ == "__main__":
    main()
