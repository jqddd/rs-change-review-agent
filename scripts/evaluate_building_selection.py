"""Common-reference building candidates and frozen policy comparison on two existing domains."""
import argparse
from datetime import datetime, timezone
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
from evaluation.core import aggregate, counts, digest_json, read_json, sha256_file, write_json
from agent_framework.building_policy_experiment import policy_row

MODELS = {
    "tinycd": ("R001", "tinycd", "rs_tinycd_detect_buildings"),
    "tinycd_whu": ("R002", "tinycd_whu", "rs_tinycd_whu_detect_buildings"),
    "snunet": ("R009", "snunet", "rs_snunet_c16_detect_buildings"),
    "bit": ("R003", "bit", "rs_bit_detect_buildings"),
    "changeformer": ("R006", "changeformer_levir", "rs_changeformer_levir_detect_buildings"),
    "mci": ("R031", "mci_road", "rs_mci_detect_buildings"),
    "ddpm_cd": ("R012", "ddpm_cd", "rs_ddpm_cd_detect_buildings"),
}


def prepare_study(out):
    samples = []
    split_path = ROOT / "reports/domain-review-20261205/ee87c46f56/split.json"
    split = read_json(split_path)
    data = Path(split["source_protocol"]["data_root"]) / "test"
    for role in ("reference", "evaluation"):
        for row in split[role]:
            files = {key: str(data / folder / row["id"]) for key, folder in
                     (("before", "A"), ("after", "B"), ("label", "label"))}
            hashes = {key: row["sha256"][folder] for key, folder in
                      (("before", "A"), ("after", "B"), ("label", "label"))}
            samples.append({"dataset_id": "levir-mci", "id": row["id"], "role": role,
                            "files": files, "sha256": hashes, "foreground": 255, "group": "reused_tiles"})
    valais_path = ROOT / "reports/cross-domain-review/90edec8187/study-index.json"
    for row in read_json(valais_path)["samples"]:
        samples.append({**row, "dataset_id": "valaiscd", "foreground": 1})
    for sample in samples:
        for key, filename in sample["files"].items():
            if sha256_file(filename) != sample["sha256"][key]:
                raise ValueError(f"Frozen input changed: {filename}")
        if Image.open(sample["files"]["before"]).size != (256, 256):
            raise ValueError("Common comparison requires native RGB256")
    ids = [(s["dataset_id"], s["id"]) for s in samples]
    if len(ids) != len(set(ids)):
        raise ValueError("Reference/test sample IDs overlap")
    models = read_json(ROOT / "configs/registry/models.json")
    snapshot = {name: {"model_id": key, "service": service, "tool": tool,
                       "weights": models[key]["checkpoint_files"], "runtime_service": models[key]["runtime_service"]}
                for name, (key, service, tool) in MODELS.items()}
    policy = {"schema_version": "1.0", "created_utc": datetime.now(timezone.utc).isoformat(),
              "samples": samples, "models": snapshot,
              "sources": [{"path": str(p), "sha256": sha256_file(p)} for p in (split_path, valais_path)],
              "fixed_tool": MODELS["tinycd"][2], "reference_f1_floor": .5,
              "reference_metric": "micro_f1_descending_then_mean_inference_seconds",
              "secondary_trigger": ["all_background", "all_foreground", "inference_failed"],
              "secondary_budget": 1, "acceptance": "nondegenerate primary; triggered secondary retains candidates for manual review",
              "llm_model": "deepseek-flash", "llm_max_calls": 4, "llm_max_turns": 6,
              "scope": "Reused LEVIR-MCI 24/48 tile split and ValaisCD Sierre24/Martigny128 geographic split. All samples had previous evaluations. Development/revalidation, not a new blind generalization claim. No threshold search.",
              "llm_execution": "Original Lagent ReAct with hash-verified replay of actual predictions. Distinct from fresh live-MCP inference. No labels are supplied to the LLM."}
    write_json(out / "study.json", policy)
    return policy


def worker(name, out):
    import torch
    study = read_json(out / "study.json")
    spec = study["models"][name]
    for item in spec["weights"]:
        if sha256_file(ROOT / item["path"]) != item["sha256"]:
            raise ValueError("Worker checkpoint differs from frozen study")
    module = import_module(f"mcp_services.{spec['service']}.server")
    service = module.service
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    started = perf_counter()
    backend = service.backend_factory(service.weight_path, "cuda")
    torch.cuda.synchronize()
    loaded = perf_counter() - started
    rows = []
    directory = out / "predictions" / name
    directory.mkdir(parents=True, exist_ok=True)
    for sample in study["samples"]:
        for phase in ("before", "after"):
            if sha256_file(sample["files"][phase]) != sample["sha256"][phase]:
                raise ValueError("Study image changed")
        started = perf_counter()
        if name == "mci":
            logits = backend.predict_logits(sample["files"]["before"], sample["files"]["after"])
            prediction = (logits.detach().cpu().numpy()[0].argmax(0) == 2).astype(np.uint8)
        else:
            prediction = np.asarray(backend.detect(sample["files"]["before"], sample["files"]["after"]))
        torch.cuda.synchronize()
        seconds = perf_counter() - started
        if prediction.shape != (256, 256) or not np.isin(prediction, (0, 1)).all():
            raise ValueError("Model prediction violates the binary256 protocol")
        path = directory / f"{sample['dataset_id']}-{sample['id']}.png"
        Image.fromarray(prediction.astype(np.uint8)).save(path)
        rows.append({"dataset_id": sample["dataset_id"], "id": sample["id"], "role": sample["role"],
                     "mask": str(path), "mask_sha256": sha256_file(path), "inference_seconds": seconds})
        if len(rows) % 32 == 0:
            print(name, len(rows), "/", len(study["samples"]), flush=True)
    write_json(out / f"{name}.json", {"study_sha256": sha256_file(out / "study.json"),
               "weights": spec["weights"], "primary_weight_sha256": sha256_file(service.weight_path),
               "load_seconds": loaded, "rows": rows})
    print(name, "finished", flush=True)


def load_predictions(out, study):
    data, references, scores = {}, [], []
    for sample in study["samples"]:
        for key, filename in sample["files"].items():
            if sha256_file(filename) != sample["sha256"][key]:
                raise ValueError("Frozen study input or annotation changed")
    for name, spec in study["models"].items():
        report = read_json(out / f"{name}.json")
        if report["study_sha256"] != sha256_file(out / "study.json") or len(report["rows"]) != len(study["samples"]):
            raise ValueError("Partial or mismatched worker output")
        if report["weights"] != spec["weights"]:
            raise ValueError("Worker checkpoint identity changed")
        for component in spec["weights"]:
            if sha256_file(ROOT / component["path"]) != component["sha256"]:
                raise ValueError("Study checkpoint changed")
        per_sample = {}
        for sample, row in zip(study["samples"], report["rows"]):
            if (sample["dataset_id"], sample["id"], sample["role"]) != (row["dataset_id"], row["id"], row["role"]):
                raise ValueError("Worker sample order changed")
            if sha256_file(row["mask"]) != row["mask_sha256"]:
                raise ValueError("Saved prediction changed")
            raw_prediction = np.asarray(Image.open(row["mask"]))
            if raw_prediction.shape != (256, 256) or not np.isin(raw_prediction, (0, 1)).all():
                raise ValueError("Saved prediction must be binary256")
            prediction = raw_prediction.astype(bool)
            label = np.asarray(Image.open(sample["files"]["label"]))
            if label.ndim == 3:
                label = label[..., 0]
            allowed = (0, 128, 255) if sample["dataset_id"] == "levir-mci" else (0, 1, 255)
            if label.shape != prediction.shape or not np.isin(label, allowed).all():
                raise ValueError("Reference taxonomy or shape differs from frozen protocol")
            valid = label != 255 if sample["dataset_id"] == "valaiscd" else np.ones_like(label, bool)
            gt = label == sample["foreground"]
            values = counts(prediction[valid], gt[valid])
            per_sample[(sample["dataset_id"], sample["id"])] = {**row, **values, "prediction": prediction,
                                                               "predicted_pixels": int(prediction.sum()), "total_pixels": int(prediction.size)}
        data[spec["tool"]] = per_sample
        for dataset in sorted({s['dataset_id'] for s in study['samples']}):
            reference = [per_sample[(s["dataset_id"], s["id"])] for s in study["samples"] if s["dataset_id"] == dataset and s["role"] == "reference"]
            test = [per_sample[(s["dataset_id"], s["id"])] for s in study["samples"] if s["dataset_id"] == dataset and s["role"] == "evaluation"]
            protocol = digest_json({"samples": [s["sha256"] for s in study["samples"] if s["dataset_id"] == dataset and s["role"] == "reference"], "task": "building_change", "foreground": dataset})
            evidence = {"tool": spec["tool"], "dataset_id": dataset, "task": "building_change", "subset_role": "routing_reference",
                        "checkpoint_sha256": report["primary_weight_sha256"], "checkpoint_components": [w["sha256"] for w in spec["weights"]],
                        "protocol_id": protocol, "sample_count": len(reference), "metrics": aggregate(reference),
                        "mean_inference_seconds": sum(r["inference_seconds"] for r in reference) / len(reference),
                        "source": str(out / "study.json"), "evidence_limit": study["scope"]}
            references.append(evidence)
            scores.append({"tool": spec["tool"], "dataset_id": dataset, "reference": aggregate(reference), "evaluation": aggregate(test),
                           "reference_count": len(reference), "evaluation_count": len(test),
                           "load_seconds": report["load_seconds"], "weights": spec["weights"]})
    write_json(out / "reference_evidence.json", {"entries": references})
    write_json(out / "candidate_scores.json", scores)
    return data, references


def rule_evaluation(study, predictions, reference, out):
    from agent_framework.domain_registry import route_building
    from algorithms.domain_review import profile_pair
    rows, profiles = [], {}
    tools = list(predictions)
    for sample in study["samples"]:
        if sample["role"] != "evaluation":
            continue
        started = perf_counter()
        profile = profile_pair(sample["files"]["before"], sample["files"]["after"])
        profile_seconds = perf_counter() - started
        route = route_building(profile, sample["dataset_id"], tools, evidence=reference)
        elapsed = perf_counter() - started
        key = sample["dataset_id"], sample["id"]
        profiles[key] = {"profile": profile, "route": route, "seconds": elapsed, "profile_seconds": profile_seconds}
        common_ok = profile["compatible_rgb_pair"] and profile["alignment"]["status"] not in ("misaligned", "refused")
        fixed = predictions[study["fixed_tool"]][key]
        rows.append(policy_row(sample, "fixed_tinycd", study["fixed_tool"], fixed if common_ok else None,
                               int(common_ok), fixed["inference_seconds"] if common_ok else 0, profile_seconds,
                               "fixed_model" if common_ok else "input_check_failed"))
        primary, backup = route["primary"], route["secondary"]
        selected, calls, seconds, reason = None, 0, 0, route["reason"]
        if primary:
            first = predictions[primary["tool"]][key]
            calls, seconds = 1, first["inference_seconds"]
            if first["prediction"].any() and not first["prediction"].all():
                selected, reason = first, "nondegenerate_primary"
            else:
                reason = "degenerate_primary_requires_review"
                if backup:
                    calls += 1
                    seconds += predictions[backup["tool"]][key]["inference_seconds"]
        rows.append(policy_row(sample, "reference_rules", primary["tool"] if primary else None, selected,
                               calls, seconds, elapsed, reason))
    write_json(out / "rule_profiles.json", [{"dataset_id": k[0], "id": k[1], **v} for k, v in profiles.items()])
    write_json(out / "policy_rows.json", rows)
    return rows, profiles


def summarize(rows):
    summary = {}
    for dataset in sorted({r['dataset_id'] for r in rows}):
        groups = {strategy: [r for r in rows if r["dataset_id"] == dataset and r["strategy"] == strategy]
                  for strategy in sorted({r["strategy"] for r in rows})}
        common = set.intersection(*[{r["id"] for r in values if r["accepted"]} for values in groups.values()])
        summary[dataset] = {}
        for name, values in groups.items():
            accepted = [r for r in values if r["accepted"]]
            summary[dataset][name] = {"offered": len(values), "accepted": len(accepted), "manual": len(values) - len(accepted),
                "manual_label_negative": sum(not r["accepted"] and r.get("label_positive_pixels") == 0 for r in values),
                "manual_label_positive": sum(not r["accepted"] and r.get("label_positive_pixels", 0) > 0 for r in values),
                "acceptance_rate": len(accepted) / len(values), "model_calls": sum(r["model_calls"] for r in values),
                "model_seconds": sum(r["model_seconds"] for r in values), "scheduler_seconds": sum(r["scheduler_seconds"] for r in values),
                "accepted_scores": aggregate(accepted) if accepted else None,
                "common_accepted_count": len(common), "common_accepted_scores": aggregate([r for r in accepted if r["id"] in common]) if common else None}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", choices=MODELS)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--llm-results", type=Path, help="Use saved LLM rows from a separately recorded context trial")
    parser.add_argument("--register-experiment", "--publish-local-evidence", dest="register_experiment", action="store_true",
                        help="Save trial evidence for registry queries, with default-route eligibility disabled")
    args = parser.parse_args()
    out = args.output.resolve() if args.output else ROOT / "reports/building-selection-20261207" / uuid4().hex[:8]
    if args.worker:
        worker(args.worker, out)
        return
    out.mkdir(parents=True, exist_ok=True)
    study = read_json(out / "study.json") if (out / "study.json").is_file() else prepare_study(out)
    for name, spec in study["models"].items():
        if (out / f"{name}.json").is_file():
            continue
        executable = ROOT / f"mcp_services/{spec['runtime_service']}/.venv/Scripts/python.exe"
        subprocess.run([str(executable), str(Path(__file__).resolve()), "--worker", name, "--output", str(out)],
                       cwd=ROOT, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    predictions, references = load_predictions(out, study)
    rows, profiles = rule_evaluation(study, predictions, references, out)
    live = None
    if args.live:
        from itertools import combinations
        comparisons = {}
        for sample in study["samples"]:
            if sample["role"] == "evaluation":
                key = sample["dataset_id"], sample["id"]
                for first, second in combinations(sorted(predictions), 2):
                    comparisons[json.dumps([*key, first, second])] = int(np.count_nonzero(
                        predictions[first][key]["prediction"] != predictions[second][key]["prediction"]))
        serializable = {tool: [{k: v for k, v in row.items() if k != "prediction"} for row in values.values()]
                        for tool, values in predictions.items()}
        write_json(out / "llm_input.json", {"predictions": serializable, "references": references, "comparisons": comparisons})
        subprocess.run([str(ROOT / "agent_runtime/.venv/Scripts/python.exe"), "-m", "agent_framework.building_policy_experiment", str(out)],
                       cwd=ROOT, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        llm_result = read_json(out / "llm_rows.json")
        live = llm_result["summary"]
        rows.extend(llm_result["rows"])
    elif args.llm_results or (out / "llm_rows.json").is_file():
        llm_path = args.llm_results.resolve() if args.llm_results else out / "llm_rows.json"
        llm_result = read_json(llm_path)
        if llm_result.get("study_sha256") != sha256_file(out / "study.json"):
            raise ValueError("LLM result study mismatch")
        live = llm_result["summary"]
        rows.extend(llm_result["rows"])
    for row in rows:
        baseline = predictions[study["fixed_tool"]][(row["dataset_id"], row["id"])]
        row["label_positive_pixels"] = baseline["tp"] + baseline["fn"]
    write_json(out / "policy_rows.json", rows)
    write_json(out / "summary.json", {"study_sha256": sha256_file(out / "study.json"), "strategies": summarize(rows),
               "live_llm": live, "scope": study["scope"], "cost_scope": "Per-image native inference measured once and reused for policy comparisons, first-call effects retained. Scheduler includes profiling and routing or LLM/tool latency. Loading, manual-review labour and data preparation excluded."})
    if args.register_experiment:
        tests = []
        for item in read_json(out / "candidate_scores.json"):
            spec = next(s for s in study["models"].values() if s["tool"] == item["tool"])
            sample_hashes = [s["sha256"] for s in study["samples"] if s["dataset_id"] == item["dataset_id"] and s["role"] == "evaluation"]
            tests.append({"tool": item["tool"], "dataset_id": item["dataset_id"], "task": "building_change",
                          "checkpoint_sha256": spec["weights"][-1]["sha256"], "checkpoint_components": [w["sha256"] for w in spec["weights"]],
                          "subset_role": "evaluation", "sample_count": item["evaluation_count"], "metrics": item["evaluation"],
                          "protocol_id": digest_json({"samples": sample_hashes, "task": "building_change", "dataset": item["dataset_id"]}),
                          "source": str(out / "candidate_scores.json"), "evidence_limit": study["scope"]})
        write_json(out / "registered_evidence.json", {"entries": references, "test_entries": tests,
                   "eligible_for_default_routing": False, "deployment_status": "development_experiment"})
    print(out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
