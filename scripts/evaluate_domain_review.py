"""Reproduce the binary building-change pilot on real LEVIR-MCI test tiles."""
import argparse
import csv
import os
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
import torch

from agent_framework.building_review import review_trigger
from agent_framework.domain_registry import BUILDING, EVIDENCE, approved_weights, load_registry, route_building
from algorithms.domain_review import FEATURES, assess_mask, match_datasets, pair_features, profile_pair, read_mask, score_masks
from evaluation.core import counts, digest_json, metrics, read_json, sha256_file, write_json
from evaluation.prepare import perturb_b
from mcp_services.tinycd.server import service as levir
from mcp_services.tinycd_whu.server import service as whu

POLICY = "levir_mci_reused_official_test_hash_partition_v1"
MODELS = dict(zip(list(BUILDING)[:2], (levir, whu)))


def ordered_rows(manifest):
    return sorted(manifest["images"], key=lambda row: digest_json([POLICY, row["name"]]))


def sample_paths(root, row):
    paths = {key: root / "test" / key / row["name"] for key in ("A", "B", "label")}
    for key, path in paths.items():
        if sha256_file(path) != row["sha256"][key]:
            raise ValueError(f"Frozen archive-verified tile changed: {path}")
    return paths


def total_scores(rows):
    return metrics({key: sum(row[key] for row in rows) for key in ("tp", "fp", "fn", "tn")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=ROOT / "work/model-suitability-eval-20261122/prepared")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/domain-review-20261205")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--reference-count", type=int, default=24)
    parser.add_argument("--test-count", type=int, default=48)
    parser.add_argument("--publish-local-evidence", action="store_true",
                        help="Write the generated reference sample evidence to the local Agent config")
    args = parser.parse_args()
    if args.reference_count < 8 or args.test_count < 1:
        parser.error("At least 8 reference tiles and 1 evaluation tile are required")
    manifest = read_json(args.prepared / "manifest.json")
    protocol = read_json(args.prepared / "protocol.json")
    if digest_json(manifest) != protocol["dataset"]["manifest_sha256"]:
        raise ValueError("Prepared test manifest hash differs from the frozen protocol")
    source = Path(manifest["data_root"])
    selected = ordered_rows(manifest)
    split = args.reference_count
    reference_rows, test_rows = selected[:split], selected[split:split+args.test_count]
    if len(test_rows) != args.test_count or len(set(row["name"] for row in reference_rows + test_rows)) != split + args.test_count:
        raise ValueError("Insufficient disjoint tile IDs for reference and evaluation subsets")
    out = args.output.resolve() / uuid4().hex[:10]
    out.mkdir(parents=True)
    torch.set_num_threads(4)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA is unavailable")
    os.environ["RS_DEVICE"] = args.device
    torch.backends.cudnn.benchmark = False

    reference_paths = {row["name"]: sample_paths(source, row) for row in reference_rows}
    test_paths = {row["name"]: sample_paths(source, row) for row in test_rows}
    reference_manifest = [{"id": row["name"], "sha256": row["sha256"]} for row in reference_rows]
    test_manifest = [{"id": row["name"], "sha256": row["sha256"]} for row in test_rows]
    protocol_id = digest_json({"policy": POLICY, "references": reference_manifest, "label": "255 building; 0/128 negative"})
    write_json(out / "split.json", {"policy": POLICY, "source_protocol": protocol["dataset"],
                                   "reference": reference_manifest, "evaluation": test_manifest})

    timings, results = {}, {}
    for tool, service in MODELS.items():
        weight = approved_weights(BUILDING[tool])
        if not weight or sha256_file(service.weight_path) != weight:
            raise ValueError(f"Checkpoint mismatch for {tool}")
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        backend = service.backend_factory(service.weight_path, args.device)
        if args.device == "cuda":
            torch.cuda.synchronize()
        load_seconds = perf_counter() - started
        results[tool] = {}
        for name, paths in {**reference_paths, **test_paths}.items():
            started = perf_counter()
            prediction = backend.detect(paths["A"], paths["B"])
            if args.device == "cuda":
                torch.cuda.synchronize()
            elapsed = perf_counter()-started
            if prediction.shape != (256, 256) or not np.isin(prediction, [0, 1]).all():
                raise ValueError("Unexpected nonbinary or wrong-grid model output")
            prediction = prediction.astype(np.uint8)
            target = out / "predictions" / tool / name
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(prediction).save(target)
            score, _, mask, truth = score_masks(target, paths["label"], 255, [0, 128], None)
            results[tool][name] = {"scores": score, "seconds": elapsed, "mask": mask, "gt": truth,
                                   "artifact": str(target)}
        timings[tool] = {"load_seconds": load_seconds, "checkpoint_sha256": weight,
                         "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None}
        del backend
        if args.device == "cuda":
            torch.cuda.empty_cache()
        print(f"Scored {len(results[tool])} real tiles using {tool}", flush=True)

    evidence = []
    for tool, values in results.items():
        records = [values[key] for key in reference_paths]
        evidence.append({"tool": tool, "dataset_id": "levir-mci", "task": "building_change",
                         "checkpoint_sha256": timings[tool]["checkpoint_sha256"], "subset_role": "routing_reference",
                         "protocol_id": protocol_id, "sample_count": len(records),
                         "metrics": total_scores([row["scores"] for row in records]),
                         "mean_inference_seconds": float(np.mean([row["seconds"] for row in records])),
                         "source": str(out / "split.json"), "evidence_limit": "local tile subset; geographic and training overlap unverified"})
    references = [{"dataset_id": "levir-mci", "task_ids": ["T01"], "size": [256, 256],
                   "samples": [{"id": name, "features": pair_features(profile_pair(paths["A"], paths["B"], False)).tolist()}
                               for name, paths in reference_paths.items()]}]
    # A separate forest gallery is usable for T05 profiling, with its own labels and task.
    forest = ROOT / "RS-Dataset/Forest-Change/prepared-test"
    forest_samples = sorted((forest / "A").glob("*.png"))[:12]
    if len(forest_samples) >= 3:
        references.append({"dataset_id": "forest", "task_ids": ["T05"], "size": [256, 256],
                           "samples": [{"id": path.name, "features": pair_features(
                               profile_pair(path, forest / "B" / path.name, False)).tolist()} for path in forest_samples]})
    write_json(out / "reference_evidence.json", {"entries": evidence})
    write_json(out / "reference_profiles.json", {"features": FEATURES, "references": references})
    for path in sorted((forest / "A").glob("*.png"))[12:17]:
        match = match_datasets(profile_pair(path, forest / "B" / path.name, False), references, "T05")
        write_json(out / "matcher" / f"forest-{path.stem}.json", match)

    recorded = []
    policy_ablation = {"metadata_and_image_checks_selected": 0,
                       "statistics_only_without_dataset_metadata_selected": 0,
                       "compatible_matcher_candidate_present": 0}
    first, second = MODELS
    for name, paths in test_paths.items():
        started = perf_counter()
        profile = profile_pair(paths["A"], paths["B"])
        matcher = match_datasets(profile, references, "T01")
        routing = route_building(profile, "levir-mci", MODELS, evidence=evidence)
        stats_only = route_building(profile, None, MODELS, evidence=evidence)
        policy_ablation["metadata_and_image_checks_selected"] += routing["primary"] is not None
        policy_ablation["statistics_only_without_dataset_metadata_selected"] += stats_only["primary"] is not None
        policy_ablation["compatible_matcher_candidate_present"] += bool(matcher["candidates"])
        routing_seconds = perf_counter()-started
        write_json(out / "routes" / f"{Path(name).stem}.json",
                   {"matcher": matcher, "declared_domain_route": routing,
                    "unidentified_domain_route": stats_only, "alignment": profile["alignment"]["status"]})
        a, b = results[first][name], results[second][name]
        truth = a["gt"]
        groups = {
            "fixed_single": (a["mask"], 1, a["seconds"]),
            "fixed_union": (a["mask"] | b["mask"], 2, a["seconds"]+b["seconds"]),
        }
        primary = routing["primary"]
        dynamic = None
        if primary:
            selected = results[primary["tool"]][name]
            state = assess_mask(selected["mask"], np.ones_like(truth))["state"]
            backup = routing["secondary"] if review_trigger(state) else None
            if state == "nondegenerate":
                dynamic = (selected["mask"], 1, routing_seconds+selected["seconds"])
            else:
                extra = results[backup["tool"]][name]["seconds"] if backup else 0
                dynamic = (None, 2 if backup else 1, routing_seconds+selected["seconds"]+extra)
        groups["dynamic"] = dynamic or (None, 0, routing_seconds)
        for group, (mask, calls, seconds) in groups.items():
            score = metrics(counts(mask, truth)) if mask is not None else None
            recorded.append({"sample": name, "strategy": group, "calls": calls, "seconds": seconds,
                             "accepted": mask is not None, **(score or {})})
            if mask is not None:
                overlay = np.zeros((*mask.shape, 3), dtype=np.uint8)
                overlay[mask & truth] = [0, 180, 0]
                overlay[mask & ~truth] = [255, 0, 0]
                overlay[~mask & truth] = [0, 100, 255]
                chart = out / "errors" / group / name
                chart.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(overlay).save(chart)
    common = {row["sample"] for row in recorded if row["strategy"] == "dynamic" and row["accepted"]}
    summaries = {}
    for group in ("fixed_single", "fixed_union", "dynamic"):
        rows = [row for row in recorded if row["strategy"] == group]
        accepted = [row for row in rows if row["accepted"]]
        summaries[group] = {"offered_samples": len(rows), "accepted_samples": len(accepted),
                            "model_calls": sum(row["calls"] for row in rows),
                            "estimated_total_policy_seconds": sum(row["seconds"] for row in rows),
                            "accepted_subset": total_scores(accepted),
                            "common_accepted_subset": total_scores([row for row in accepted if row["sample"] in common])}
    with (out / "per_sample.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in recorded for key in row)))
        writer.writeheader()
        writer.writerows(recorded)

    shifts = []
    for name, paths in list(test_paths.items())[:12]:
        with Image.open(paths["B"]) as source_b:
            shifted = perturb_b(np.asarray(source_b), "shift_4_4", name)
        target = out / "controlled_shift" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(shifted).save(target)
        profile = profile_pair(paths["A"], target)
        shift_route = route_building(profile, "levir-mci", MODELS, evidence=evidence)
        shifts.append({"tile": name, "perturbation": "only T2 translated +4px along x and y",
                       "alignment": profile["alignment"]["status"],
                       "decision": shift_route["decision"], "detector_dispatched": bool(shift_route["primary"])})
    write_json(out / "controlled_shift.json", {"cases": shifts, "shifted_pairs": len(shifts),
               "stopped_before_detector": sum(not row["detector_dispatched"] for row in shifts)})

    if args.publish_local_evidence:
        existing = read_json(EVIDENCE) if EVIDENCE.is_file() else {}
        existing["entries"] = [row for row in existing.get("entries", ()) if row["dataset_id"] != "levir-mci"] + evidence
        write_json(EVIDENCE, existing)
        reference_path = ROOT / "configs/agent/domain-references.json"
        galleries = read_json(reference_path)["references"] if reference_path.is_file() else []
        updated = {row["dataset_id"]: row for row in galleries + references}
        write_json(reference_path, {"features": FEATURES, "references": list(updated.values())})

    # Preserve the study manifest. Availability and scores are kept separately
    # from paper claims and tied to the exact runtime weight bytes.
    for key, value in load_registry().items():
        write_json(out / "registry" / f"{key}.json", value)
    report = {"device": args.device, "reference_tiles": len(reference_rows), "test_tiles": len(test_rows),
              "protocol_id": protocol_id, "per_checkpoint_test": {
                  tool: total_scores([values[name]["scores"] for name in test_paths]) for tool, values in results.items()},
              "model_timings": timings, "strategies": summaries, "routing_input_ablation": policy_ablation,
              "controlled_shift": {"pairs": len(shifts), "stopped_before_detector":
                                   sum(not row["detector_dispatched"] for row in shifts)},
              "fixed_union_rule": "pixelwise OR of both building masks",
              "timing_scope": "in-process inference and routing replay; excludes MCP startup, model loading, artifact writes and LLM",
              "limits": ["One labeled building dataset used in the comparison.",
                         "Reference and evaluation tile IDs are disjoint. Source scene, geography and upstream training overlaps are unverified.",
                         "Matcher has one compatible reference gallery per demonstrated task. Top-1 matches do not establish multi-domain discrimination.",
                         "No visual embedding run. Statistical matching did not assign evidence for unknown dataset identities.",
                         "Preview colors: green TP, red FP, blue FN."]}
    write_json(out / "summary.json", report)
    print(str(out / "summary.json"), flush=True)


if __name__ == "__main__":
    main()
