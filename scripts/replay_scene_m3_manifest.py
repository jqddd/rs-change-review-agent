"""Replay a frozen list of RGB256 targets. Optional independent points are for scoring only."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from algorithms.registration.structural import IMPLEMENTATION
from algorithms.registration.target import evaluate, load_rgb
from scripts.evaluate_scene_m3_recovery import checked_decision


def _path(directory, path):
    if not isinstance(path, str) or not path or path.startswith(("//", "\\\\")):
        raise ValueError("Expected a local file")
    return (directory / path).resolve(strict=True)


def _grid_support(xy):
    quadrants = len(np.unique(xy >= 128, axis=0))
    hull = cv2.contourArea(cv2.convexHull(xy.astype(np.float32))) / 65536
    return quadrants == 4 and hull >= .25


def audit_points(reference, offset):
    """Independent check points, local pixel centres, [x1,y1,x2,y2]. Never sent to M3."""
    if (not isinstance(reference, dict) or reference.get("frame") != "target_local_pixel_centres"
            or not isinstance(reference.get("source"), str) or not reference["source"].strip()):
        raise ValueError("Independent points need their source and coordinate frame")
    points = np.asarray(reference["points"])
    if (points.ndim != 2 or points.shape[1] != 4 or len(points) < 6 or points.dtype.kind not in "fiu"
            or not np.isfinite(points).all() or points.min() < 0 or points.max() > 255):
        raise ValueError("Need at least six local, finite, in-bounds point pairs")
    a, b = np.split(points.astype(float), 2, axis=1)
    if any(len(np.unique(p, axis=0)) != len(points) or not _grid_support(p) for p in (a, b)):
        raise ValueError("Independent points must be distinct and distributed on both grids")
    d = b - a
    errors = {}
    for stage, delta in (("original", d), ("candidate", d-offset)):
        residual = np.linalg.norm(delta, axis=1)
        errors.update({stage+"_rmse": float(np.sqrt(np.mean(residual**2))),
                       stage+"_max": float(residual.max()), stage+"_within_one": bool(residual.max() <= 1.)})
    return dict(control_source=reference["source"], point_count=len(points), **errors)


def examine(directory, job, allow_repair, classify=None):
    x, y, w, h = job["target"]
    if (w, h) != (256, 256):
        raise ValueError("Expected the original 256x256 T1 target")
    parents = []
    for key in ("before", "after"):
        expected = job[key+"_sha256"]
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError("Missing input hash")
        parents.append(load_rgb(_path(directory, job[key]), expected)[0])
    report, _ = evaluate(*parents, x, y, allow_repair=allow_repair)
    checked_decision(report, classify)
    row = dict(id=job["id"], domain=job["domain"], x=x, y=y,
               initial=report["initial"]["status"], status=report["status"], reason=report["reason"],
               accepted=report["accepted"], attempted="recheck" in report, repaired=report["repaired"])
    offset = report["repair"]["sampling_offset"] if "recheck" in report else [0, 0]
    row.update(dx=offset[0], dy=offset[1])
    if "reference" in job:
        row.update(audit_points(job["reference"], offset))
    return row, report


def run(manifest, output, *, allow_repair=False, classify=None):
    raw = manifest.read_bytes()
    doc = json.loads(raw)
    if doc.get("schema") != "scene_m3_windows_v1" or not isinstance(doc.get("windows"), list) or not doc["windows"]:
        raise ValueError("Expected a nonempty scene_m3_windows_v1 manifest")
    seen = set()
    for job in doc["windows"]:
        if (not all(isinstance(job.get(k), str) and job[k].strip() for k in ("id", "domain"))
                or job["id"] in seen):
            raise ValueError("Need a domain and unique window ID")
        seen.add(job["id"])
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, job in enumerate(doc["windows"]):
        try:
            row, report = examine(manifest.parent, job, allow_repair, classify)
        except (KeyError, TypeError, ValueError, OSError, cv2.error) as error:
            row = dict(id=job["id"], domain=job["domain"], status="invalid", accepted=False,
                       repaired=False, reason=str(error))
            report = {"error": str(error)}
        proof = output/f"case-{index:04}.json"
        proof.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf8")
        rows.append(dict(row, evidence=proof.name, evidence_sha256=sha256(proof.read_bytes()).hexdigest()))
    with (output/"cases.csv").open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(method=IMPLEMENTATION, manifest_sha256=sha256(raw).hexdigest(),
                   allow_repair=allow_repair, scene_checked=bool(classify), total=len(rows),
                   by_domain=dict(Counter(r["domain"] for r in rows)),
                   statuses=dict(Counter(r["status"] for r in rows)),
                   accepted=sum(r["accepted"] for r in rows), repaired=sum(r["repaired"] for r in rows),
                   scored=sum("point_count" in r for r in rows),
                   accepted_with_points=sum(r["accepted"] and "point_count" in r for r in rows),
                   failed_point_audit=sum(r["accepted"] and r.get("candidate_within_one") is False for r in rows))
    (output/"summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scene-root", type=Path)
    parser.add_argument("--allow-repair", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    classify = None
    if args.scene_root:
        sys.path.insert(0, str(args.scene_root.resolve()))
        from agent_framework.scene_measurement import _classify
        classify = _classify
    result = run(args.manifest.resolve(strict=True), args.out, allow_repair=args.allow_repair, classify=classify)
    print(json.dumps(result, ensure_ascii=False))
    if result["statuses"].get("invalid") or result["failed_point_audit"]:
        raise SystemExit(1)
