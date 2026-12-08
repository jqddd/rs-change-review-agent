"""Held-out building evaluation, data-domain matching and policy ablations."""
import argparse
import os
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from PIL import Image
import torch

from agent_framework.building_review import review_trigger
from agent_framework.domain_registry import BUILDING, EVIDENCE, approved_weights, load_registry, route_building
from algorithms.domain_embeddings import SAMPairEncoder
from algorithms.domain_review import FEATURES, assess_mask, match_datasets, pair_features, profile_pair, read_mask
from algorithms.registration.inference import AlignmentInspector
from evaluation.core import counts, digest_json, metrics, read_json, sha256_file, write_json
from evaluation.domain_split import select_role, validate_split, verify_paths
from evaluation.prepare import perturb_b
from scripts.evaluate_domain_review import MODELS, total_scores


def prepare_index(path, reference_count, test_count):
    index = read_json(path)
    audit = validate_split(index)
    samples = []
    for role, count in (("reference", reference_count), ("evaluation", test_count)):
        for row in select_role(index["samples"], role, count, audit["dataset_id"]):
            files = verify_paths(row)
            label, valid, _ = read_mask(files["label"], index.get("foreground", 1),
                                       index.get("ignore"), index.get("classes", [0, 1]))
            if label.shape != (256, 256) or not valid.any():
                raise ValueError("Building evaluation requires a native 256 grid with valid ground truth")
            samples.append({"id": row["id"], "group": row["source_group"], "role": role,
                            "sha256": row["sha256"], "files": files, "truth": label, "valid": valid})
    return {**audit, "samples": samples, "index_sha256": sha256_file(path),
            "source": index["source"], "split_scope": index["split_scope"]}


def prior_mci_summary(prior_dir):
    manifest = read_json(prior_dir / "split.json")
    data = Path(manifest["source_protocol"]["data_root"]) / "test"
    samples = []
    for role in ("reference", "evaluation"):
        for row in manifest[role]:
            filename = row["id"]
            images = {side: data / key / filename for side, key in (("before", "A"), ("after", "B"))}
            for side, key in (("before", "A"), ("after", "B")):
                if sha256_file(images[side]) != row["sha256"][key]:
                    raise ValueError(f"LEVIR-MCI input differs from original study: {filename}")
            samples.append({"id": filename, "role": role, "files": images})
    return {"dataset_id": "levir-mci", "samples": samples,
            "building_comparison": read_json(prior_dir / "summary.json")["strategies"]}


def infer(samples, device, out):
    runtime, predictions = {}, {}
    for tool, service in MODELS.items():
        expected = approved_weights(BUILDING[tool])
        if not expected or sha256_file(service.weight_path) != expected:
            raise ValueError(f"Expected pinned model weight for {tool}")
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        backend = service.backend_factory(service.weight_path, device)
        if device == "cuda":
            torch.cuda.synchronize()
        load_seconds = perf_counter() - start
        rows = {}
        for sample in samples:
            start = perf_counter()
            prediction = np.asarray(backend.detect(sample["files"]["before"], sample["files"]["after"]))
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = perf_counter() - start
            if prediction.shape != sample["truth"].shape or not np.isin(prediction, [0, 1]).all():
                raise RuntimeError(f"Invalid predictor mask from {tool}")
            path = out / "predictions" / tool / f"{sample['id']}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(prediction.astype(np.uint8)).save(path)
            rows[sample["id"]] = (prediction.astype(bool), elapsed)
        runtime[tool] = {"checkpoint_sha256": expected, "load_seconds": load_seconds,
                         "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None}
        predictions[tool] = rows
        del backend
        print(f"{tool}: {len(rows)} native predictions", flush=True)
    return runtime, predictions


def evaluate(index, predictions, runtime, out):
    dataset = index["dataset_id"]
    ref = [row for row in index["samples"] if row["role"] == "reference"]
    test = [row for row in index["samples"] if row["role"] == "evaluation"]
    protocol = digest_json({"dataset": dataset, "samples": [row["sha256"] for row in ref]})
    evidence = []

    def score(sample, prediction):
        valid = sample["valid"]
        return metrics(counts(prediction[valid], sample["truth"][valid]))

    for tool, estimates in predictions.items():
        evidence.append({"task": "building_change", "dataset_id": dataset, "tool": tool,
                         "subset_role": "routing_reference", "protocol_id": protocol,
                         "sample_count": len(ref), "checkpoint_sha256": runtime[tool]["checkpoint_sha256"],
                         "mean_inference_seconds": float(np.mean([estimates[row["id"]][1] for row in ref])),
                         "metrics": total_scores([score(row, estimates[row["id"]][0]) for row in ref]),
                         "source": str(out / "study-index.json"), "evidence_limit": index["split_scope"]})
    first, second = MODELS
    individual = {tool: [] for tool in MODELS}
    strategies = {policy: [] for policy in ("fixed_levir", "fixed_union", "dynamic")}
    routes = []
    for row in test:
        before, after = row["files"]["before"], row["files"]["after"]
        start = perf_counter()
        profile = profile_pair(before, after)
        decision = route_building(profile, dataset, MODELS, evidence=evidence)
        cost = perf_counter() - start
        sample_id = row["id"]
        a, ta = predictions[first][sample_id]
        b, tb = predictions[second][sample_id]
        individual[first].append(score(row, a))
        individual[second].append(score(row, b))
        primary = decision["primary"]
        state, secondary = "no_automatic_selection", None
        picked, dynamic_calls = None, 0
        if primary:
            p, latency = predictions[primary["tool"]][sample_id]
            dynamic_calls += 1
            cost += latency
            state = assess_mask(p, np.ones_like(p))["state"]
            if review_trigger(state) and decision["secondary"]:
                secondary = decision["secondary"]["tool"]
                dynamic_calls += 1
                cost += predictions[secondary][sample_id][1]
            if state == "nondegenerate":
                picked = p
        routes.append({"id": sample_id, "alignment": profile["alignment"]["status"],
                       "primary": primary["tool"] if primary else None, "secondary": secondary,
                       "route_reason": decision["reason"], "minimum_reference_f1": decision["minimum_reference_f1"],
                       "mask_state": state, "manual_review": picked is None})
        for kind, estimate, calls, seconds in (("fixed_levir", a, 1, ta),
                                                ("fixed_union", a|b, 2, ta+tb),
                                                ("dynamic", picked, dynamic_calls, cost)):
            accepted = estimate is not None
            strategies[kind].append({"id": sample_id, "accepted": accepted, "calls": calls,
                                     "seconds": seconds, **(score(row, estimate) if accepted else {})})
            if accepted:
                g, v = row["truth"], row["valid"]
                overlay = np.zeros((*g.shape, 3), dtype=np.uint8)
                overlay[estimate & g & v] = (0, 180, 0)
                overlay[estimate & ~g & v] = (255, 0, 0)
                overlay[~estimate & g & v] = (0, 100, 255)
                path = out / "errors" / kind / f"{sample_id}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(overlay).save(path)
    common = {row["id"] for row in strategies["dynamic"] if row["accepted"]}
    summary = {}
    for kind, rows in strategies.items():
        accepted = [row for row in rows if row["accepted"]]
        summary[kind] = {"offered_samples": len(rows), "accepted_samples": len(accepted),
                         "model_calls": sum(row["calls"] for row in rows),
                         "estimated_total_policy_seconds": sum(row["seconds"] for row in rows),
                         "accepted_subset": total_scores(accepted),
                         "common_accepted_subset": total_scores([row for row in accepted if row["id"] in common])}
    write_json(out / "routes.json", routes)
    write_json(out / "per_sample.json", strategies)
    return {"per_checkpoint_test": {key: total_scores(value) for key, value in individual.items()},
            "strategies": summary, "reference_evidence": evidence,
            "positive_test_pairs": sum(bool((row["truth"] & row["valid"]).any()) for row in test)}


def publish_evidence(index, results, out):
    dataset = index["dataset_id"]
    test = [row for row in index["samples"] if row["role"] == "evaluation"]
    protocol = digest_json({"dataset": dataset, "samples": [row["sha256"] for row in test]})
    test_entries = [
        dict(row, subset_role="evaluation", protocol_id=protocol, sample_count=len(test),
             source=str(out / "summary.json"), metrics=results["per_checkpoint_test"][row["tool"]])
        for row in results["reference_evidence"]
    ]
    for row in test_entries:
        row.pop("mean_inference_seconds")
    existing = read_json(EVIDENCE) if EVIDENCE.is_file() else {}
    for key, rows in (("entries", results["reference_evidence"]), ("test_entries", test_entries)):
        existing[key] = [row for row in existing.get(key, ()) if row["dataset_id"] != dataset] + rows
    write_json(EVIDENCE, existing)


def analyze_binary_errors(rows):
    """Stratify complete-coverage predictions by annotated change size."""
    groups = {"no_annotated_change": [], "change_at_most_1pct": [], "change_over_1pct": []}
    for row in rows:
        positives = row["tp"] + row["fn"]
        total = positives + row["tn"] + row["fp"]
        group = ("no_annotated_change" if not positives else
                 "change_at_most_1pct" if positives / total <= .01 else "change_over_1pct")
        groups[group].append(row)
    return {
        "groups": {group: {"samples": len(cases), **total_scores(cases)} for group, cases in groups.items()},
        "largest_false_positives_on_negative_tiles": [
            {"id": row["id"], "fp": row["fp"]} for row in
            sorted(groups["no_annotated_change"], key=lambda row: -row["fp"])[:5] if row["fp"]
        ],
        "largest_false_negatives": [
            {"id": row["id"], "fn": row["fn"]} for row in
            sorted(rows, key=lambda row: -row["fn"])[:5] if row["fn"]
        ],
        "overlay_colors": {"tp": "green", "fp": "red", "fn": "blue"},
    }


def matcher_ablation(datasets, encoder, out, count):
    galleries, center, trials = [], {}, []
    feature_seconds = 0.0
    for dataset in datasets:
        domain = dataset["dataset_id"]
        reference = [row for row in dataset["samples"] if row["role"] == "reference"][:count]
        evaluation = [row for row in dataset["samples"] if row["role"] == "evaluation"][:count]
        gallery, vectors = [], []
        for row in reference + evaluation:
            before, after = row["files"]["before"], row["files"]["after"]
            profile = profile_pair(before, after, check_alignment=False)
            started = perf_counter()
            vector = encoder.describe(before, after)
            feature_seconds += perf_counter() - started
            if row["role"] == "reference":
                gallery.append({"id": row["id"], "features": pair_features(profile).tolist()})
                vectors.append(vector)
            else:
                trials.append({"domain": domain, "id": row["id"], "profile": profile, "embedding": vector})
        gallery = {"dataset_id": domain, "task_ids": ["T01"], "size": [256, 256], "samples": gallery}
        galleries.append(gallery)
        centroid = np.vstack(vectors).mean(0)
        center[domain] = centroid/np.linalg.norm(centroid)
    rows = []
    for trial in trials:
        route = match_datasets(trial["profile"], galleries, "T01")["candidates"]
        statistics = {row["dataset_id"]: row["distance"] for row in route}
        embeddings = {domain: float(1-trial["embedding"]@prototype) for domain, prototype in center.items()}
        # Normalize two distance families within this shortlist. Equal
        # weights are fixed before evaluation. Ties remain undecided.
        def scaled(distances, domain):
            low, high = min(distances.values()), max(distances.values())
            return (distances[domain]-low)/max(high-low, 1e-9)
        combined = {domain: (scaled(statistics, domain)+scaled(embeddings, domain))/2 for domain in center}
        def winner(distances):
            ordered = sorted(distances, key=distances.get)
            return ordered[0] if abs(distances[ordered[0]]-distances[ordered[1]]) > 1e-8 else None
        rows.append({"dataset_id": trial["domain"], "id": trial["id"], "metadata_only": None,
                     "metadata_and_statistics": winner(statistics),
                     "metadata_and_embedding": winner(embeddings),
                     "metadata_statistics_embedding": winner(combined),
                     "statistical_distances": statistics, "embedding_distances": embeddings})
    summary = {}
    for mode in ("metadata_only", "metadata_and_statistics", "metadata_and_embedding", "metadata_statistics_embedding"):
        decided = [row for row in rows if row[mode]]
        correct = sum(row[mode] == row["dataset_id"] for row in decided)
        summary[mode] = {"samples": len(rows), "decided": len(decided), "correct": correct,
                         "top1_accuracy_with_abstentions_as_misses": correct/len(rows)}
    report = {"summary": summary, "trials": rows, "encoder": encoder.backend.provenance(),
              "encoder_load_seconds": encoder.load_seconds, "feature_seconds": feature_seconds,
              "study_scope": "RGB256 compatibility metadata; domain ID and location withheld from matcher"}
    write_json(out / "matcher-ablation.json", report)
    return galleries, report


def alignment_recheck(samples, out):
    records = []
    source = out / "controlled_shift"
    source.mkdir()
    for row in samples:
        if row["role"] != "evaluation":
            continue
        before, after = row["files"]["before"], row["files"]["after"]
        identifier = row["id"]
        with Image.open(after) as image:
            shifted = perturb_b(np.asarray(image), "shift_4_4", identifier)
        target = source / f"{identifier}.png"
        Image.fromarray(shifted).save(target)
        for position, phase in ((after, "original"), (target, "translated_T2_plus4_plus4")):
            baseline = AlignmentInspector().inspect(before, position)
            revised = profile_pair(before, position)["alignment"]
            records.append({"id": identifier, "condition": phase, "old_status": baseline["status"],
                            "current_status": revised["status"], "current_method": revised["method"]})
    write_json(out / "alignment-ablation.json", {"cases": records})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair_index", type=Path)
    parser.add_argument("--prior", type=Path, default=ROOT/"reports/domain-review-20261205/ee87c46f56")
    parser.add_argument("--output", type=Path, default=ROOT/"reports/cross-domain-review")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--reference-count", type=int, default=24)
    parser.add_argument("--test-count", type=int, default=128)
    parser.add_argument("--matcher-count", type=int, default=16)
    parser.add_argument("--publish-local-evidence", action="store_true")
    args = parser.parse_args()
    if min(args.reference_count, args.test_count) < 8 or not 3 <= args.matcher_count <= min(args.reference_count, args.test_count):
        parser.error("Use at least 8 samples per role and 3+ for the matcher")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    os.environ["RS_DEVICE"] = args.device
    index = prepare_index(args.pair_index, args.reference_count, args.test_count)
    if index["dataset_id"] == "levir-mci":
        raise ValueError("The external index must represent a different dataset than levir-mci")
    out = args.output.resolve() / uuid4().hex[:10]
    out.mkdir(parents=True)
    portable = {**index, "samples": [dict(id=row["id"], role=row["role"], group=row["group"],
                                         files={key: str(path) for key, path in row["files"].items()},
                                         sha256=row["sha256"]) for row in index["samples"]]}
    write_json(out / "study-index.json", portable)
    runtime, predictions = infer(index["samples"], args.device, out)
    results = evaluate(index, predictions, runtime, out)
    per_sample = read_json(out / "per_sample.json")
    write_json(out / "error-analysis.json", {strategy: analyze_binary_errors(per_sample[strategy])
               for strategy in ("fixed_levir", "fixed_union")})
    report = {"dataset_id": index["dataset_id"], "reference_samples": args.reference_count,
              "test_samples": args.test_count, "split_groups": index["groups"],
              "runtime": runtime, "building": results}
    write_json(out / "summary.json", report)
    existing = read_json(ROOT/"configs/agent/domain-references.json")["references"]
    mci = prior_mci_summary(args.prior.resolve())
    report["prior_levir_mci_strategies"] = mci["building_comparison"]
    encoder = SAMPairEncoder(args.device)
    galleries, match_report = matcher_ablation([mci, index], encoder, out, args.matcher_count)
    report["matcher"] = match_report["summary"]
    alignment_recheck(mci["samples"], out)
    report["alignment_experiment"] = str(out / "alignment-ablation.json")
    if args.publish_local_evidence:
        dataset = index["dataset_id"]
        publish_evidence(index, results, out)
        gallery = next(row for row in galleries if row["dataset_id"] == dataset)
        write_json(ROOT/"configs/agent/domain-references.json",
                   {"features": FEATURES, "references": [row for row in existing if row["dataset_id"] != dataset]+[gallery]})
    for name, data in load_registry().items():
        write_json(out/"registry"/f"{name}.json", data)
    write_json(out / "summary.json", report)
    print(out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
