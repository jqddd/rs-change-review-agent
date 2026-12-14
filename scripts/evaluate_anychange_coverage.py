"""Measure automatic AnyChange proposal coverage on frozen annotated RGB test pairs."""
import argparse
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label

from algorithms.anychange.backend import AnyChangeBackend, checkpoint_profile
from evaluation.core import aggregate, counts, digest_json, ratio, read_json, sha256_file, write_json

MIN_REGION_SIZE = 16
MATCH_IOU = 0.5


def score_regions(truth, masks):
    components, _ = label(truth, structure=np.ones((3, 3), dtype=np.uint8))
    areas = masks.sum(axis=(1, 2))
    results = []
    for region, bbox in enumerate(find_objects(components), 1):
        inside = components[bbox] == region
        area = int(inside.sum())
        if area < MIN_REGION_SIZE:
            continue
        overlap = (masks[(slice(None), *bbox)] & inside).sum(axis=(1, 2))
        best = float(np.max(overlap / (areas + area - overlap))) if len(masks) else 0.0
        results.append({"area": area, "best_candidate_iou": best})
    return results


def point_trials(before, after, truth, backend, policy):
    components, _ = label(truth, structure=np.ones((3, 3), dtype=np.uint8))
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    trials = []
    for target, region in (("change", components == sizes.argmax()),
                           ("background", ~truth)):
        if target == "change" and sizes.max() < MIN_REGION_SIZE:
            continue
        yy, xx = np.nonzero(region)
        if not len(yy):
            continue
        index = np.argmin((xx - xx.mean())**2 + (yy - yy.mean())**2)
        point = {"x": int(xx[index]), "y": int(yy[index]), "temporal": "after"}
        try:
            prediction = backend.predict(before, after, policy, point=point)
        except ValueError as exc:
            if "no usable point-query mask" not in str(exc):
                raise
            trials.append({"target": target, "point": point, "status": "no_query_proposal"})
            continue
        masks = prediction["masks"]
        coverage = (masks & region).sum(axis=(1, 2))
        union = (masks | region).sum(axis=(1, 2))
        best = float(np.max(coverage / union)) if len(masks) and target == "change" else None
        trials.append({"target": target, "point": point, "status": "success", "candidate_count": len(masks),
                       "best_target_iou": best, "candidate_covers_point": bool(masks[:, point["y"], point["x"]].any())})
    return trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--points", action="store_true")
    parser.add_argument("--policy", type=Path, default=ROOT / "RS-Dataset" / "mcp-smoke" / "t18" / "policy.json")
    args = parser.parse_args()
    index = read_json(args.manifest)
    if index["split"] != "test" or index["native_size"] != 256 or not 0 < args.count <= len(index["pairs"]):
        raise ValueError("A frozen 256×256 original-size annotated test manifest is required")
    policy = read_json(args.policy)
    selected = sorted(index["pairs"], key=lambda row: digest_json(["anychange-test-v1", row["source_id"]]))[:args.count]
    backend = AnyChangeBackend(checkpoint_profile(), args.device)
    mode = "point" if args.points else "automatic"
    out = ROOT / "reports" / "labelled-task-coverage" / f"{index['dataset']}-anychange-{mode}-{uuid4().hex[:8]}"
    out.mkdir(parents=True)
    rows = []
    for row in selected:
        values = {}
        for role, filename in row["files"].items():
            path = Path(filename)
            if sha256_file(path) != row["sha256"][role]:
                raise ValueError(f"Test raster changed: {path}")
            with Image.open(path) as image:
                values[role] = np.array(image)
        truth = values["label"]
        if truth.shape != (256, 256) or not np.isin(truth, (0, 1)).all():
            raise ValueError("Invalid frozen binary reference mask")
        if any(values[key].shape != (256, 256, 3) or values[key].dtype != np.uint8 for key in ("before", "after")):
            raise ValueError("Expected native RGB256 uint8 images")
        started = perf_counter()
        if args.points:
            trials = point_trials(values["before"], values["after"], truth == 1, backend, policy)
            rows.append({"name": row["source_id"], "trials": trials, "seconds": perf_counter() - started})
            print(f"{len(rows)}/{args.count}: {row['source_id']}", flush=True)
            continue
        prediction = backend.predict(values["before"], values["after"], policy)
        elapsed = perf_counter() - started
        masks = prediction["masks"]
        if masks.dtype != bool or masks.shape[1:] != (256, 256):
            raise ValueError("Unexpected AnyChange candidate mask encoding")
        union = masks.any(axis=0)
        path = out / f"candidates-{len(rows):03d}.npz"
        np.savez_compressed(path, **prediction, union=union)
        rows.append({"name": row["source_id"], **counts(union, truth), "candidates": len(masks),
                     "regions": score_regions(truth, masks), "seconds": elapsed,
                     "prediction": str(path), "prediction_sha256": sha256_file(path)})
        print(f"{len(rows)}/{args.count}: {row['source_id']}", flush=True)
    report_common = {"dataset": index["dataset"], "scope": index["split_limit"],
                     "input_manifest": str(args.manifest), "manifest_sha256": sha256_file(args.manifest),
                     "policy": policy, "policy_sha256": sha256_file(args.policy), "provenance": backend.provenance()}
    write_json(out / "per_sample.json", rows)
    if args.points:
        trials = [trial for row in rows for trial in row["trials"]]
        positive = [trial for trial in trials if trial["target"] == "change"]
        negative = [trial for trial in trials if trial["target"] == "background"]
        write_json(out / "summary.json", {**report_common, "mode": mode, "sample_count": len(rows),
                   "positive_query_count": len(positive), "background_query_count": len(negative),
                   "positive_matches_iou_0_5": sum((trial.get("best_target_iou") or 0) >= MATCH_IOU for trial in positive),
                   "background_queries_with_candidate_at_point": sum(trial.get("candidate_covers_point", False) for trial in negative),
                   "no_query_proposal": sum(trial["status"] == "no_query_proposal" for trial in trials),
                   "limit": "Label-guided benchmark points in the largest labeled region or the background. No semantic instance labels or autonomous point-selection evaluation."})
        print(out / "summary.json", flush=True)
        return
    regions = [item for row in rows for item in row["regions"]]
    matches = sum(item["best_candidate_iou"] >= MATCH_IOU for item in regions)
    write_json(out / "summary.json", {**report_common, "mode": mode,
               "proposal_count": sum(row["candidates"] for row in rows), "reference_region_count": len(regions),
               "matched_reference_region_count": matches, "reference_region_recall": ratio(matches, len(regions)),
               "reference_region_protocol": {"connectivity": 8, "min_pixels": MIN_REGION_SIZE, "minimum_iou": MATCH_IOU},
               "scores": aggregate(rows),
               "limit": "Automatic class-agnostic proposals scored against connected binary GT regions, not instance masks or point-query evaluation"})
    print(out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
