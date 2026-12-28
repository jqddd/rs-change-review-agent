"""Host-only result lookup. Never expose the returned local paths as model input or URLs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from agent_framework.scene_spatial import digest
from .assets import local_file


def _require(condition):
    if not condition:
        raise ValueError("Unverified Scene C delivery")


def _read(path):
    _require(local_file(path) == path)
    return json.loads(path.read_bytes())


def _files(root, artifacts, evidence):
    """Check the complete delivery, including private records, before returning any files."""
    files, state = {}, {}
    for kind, raw in artifacts.items():
        path = Path(raw)
        _require(path.is_relative_to(root) and ".." not in path.parts and local_file(path) == path)
        size = path.stat().st_size
        _require(size > 0 and raw in evidence and digest(path) == evidence[raw])
        item = {"path": raw, "sha256": evidence[raw], "size_bytes": size}
        if kind in {"monitor_state", "monitor_arrays"}:
            state[kind] = item
        elif kind not in {"run_record", "native_output", "native_parameters", "native_log"}:
            files[kind] = item
    _require(files and (not state or set(state) == {"monitor_state", "monitor_arrays"}))
    return {"files": files, "host_state": state}


def _building(work, args, question_hash, receipt):
    _require(receipt.get("public_delivery") is True and receipt.get("outcome") == "estimate"
             and receipt.get("reason") == "delivered")
    job = work / "job.json"
    _require(args["--job"] == str(job) and local_file(job) == job)
    fingerprint = digest(job)
    binding = sha256(f"{question_hash}:{fingerprint}".encode("ascii")).hexdigest()
    _require(args["--job-binding-sha256"] == binding)
    result = _read(work / "run" / "result.json")
    root = work / "run" / "job" / "customer-delivery"
    publication = result["publication"]
    _require(result["job_sha256"] == fingerprint and result["stage"] == "terminal"
             and result["public_delivery"] is True and result["outcome"] == "estimate"
             and result["reason"] == "delivered" and publication["verified"] is True
             and publication["path"] == str(root) and publication["sha256"] == result["publication_sha256"])
    for field in ("changed_pixels", "valid_pixels", "region_count"):
        _require(result[field] == receipt[field])
    artifacts = result.get("artifacts") or {"mask_label": result["mask"], "support": result["support"],
                                           "overlay": result["overlay"], "report": result["report"],
                                           "statistics": result["report_json"]}
    evidence = {str(root / name): value for name, value in publication["sha256"].items()}
    _require(set(artifacts.values()) == set(evidence))
    return [dict(_files(root, artifacts, evidence), backend=result["backend"])]


def _legacy(work, args, question_hash, prepared, receipt):
    _require(receipt.get("status") == "delivered" and receipt.get("reason_code") == "required_artifacts_verified")
    config = work / "request.json"
    _require(args["--legacy-config"] == str(config) and local_file(config) == config
             and digest(config) == args["--legacy-sha256"])
    target, = _read(config)["targets"]
    run, = work.glob("legacy-*")
    _require(run.is_dir() and run.resolve() == run and not (run / "handoff-stop.json").exists()
             and not (run / "handoff-error.log").exists())
    handoff, trace = _read(run / "handoff.json"), _read(run / "adaptive_result.json")
    _require(handoff["config_sha256"] == args["--legacy-sha256"] and handoff["question_sha256"] == question_hash
             and handoff["target"] == target and trace["intent"] == handoff["intent"]
             and trace["status"] == "completed" and trace["reason"] == receipt["reason_code"]
             and trace["calls"] == receipt["tool_calls"] and trace["intent"]["priority"] == receipt["priority"])
    for key in ("task_id", "operation", "requirement"):
        _require(target[key] == prepared[key] == receipt[key] == trace["intent"]["task" if key == "task_id" else key])
    deliveries = trace["deliveries"]
    _require(len(deliveries) == receipt["delivery_count"] == (2 if target["operation"] == "chain" else 1))
    if "spatial" in trace:
        delivery, = deliveries
        evidence = {row["path"]: row["sha256"] for row in trace["verified_artifacts"]}
        _require(set(evidence) == set(delivery["artifacts"].values()))
        for field in ("changed_pixels", "valid_pixels", "region_count", "covered_tiles"):
            _require(trace["spatial"][field] == receipt[field])
        return [dict(_files(run / "customer-delivery", delivery["artifacts"], evidence), tool=delivery["tool"])]
    calls = _read(run / "invocations.json")
    results = []
    for delivery in deliveries:
        tool = delivery["tool"]
        call, = (item for item in calls if item["tool"] == tool and item["ok"] is True)
        evidence = {row["path"]: row["sha256"] for row in call["verified_artifacts"]}
        declared = {row["kind"]: row["path"] for row in call["result"]["artifacts"]}
        _require(all(declared.get(k) == path for k, path in delivery["artifacts"].items()))
        results.append(dict(_files(run, delivery["artifacts"], evidence), tool=tool))
    if "candidate_products" in target:
        product = _read(run / "candidate-products.json")
        _require(product["status"] == "delivered" and receipt.get("candidate_only") is True)
        for field in ("changed_pixels", "valid_pixels", "region_count"):
            _require(product["summary"][field] == receipt[field])
        evidence = {row["path"]: row["sha256"] for row in product["verified_artifacts"]}
        extra = _files(run / "customer-delivery", product["artifacts"], evidence)
        _require(len(results) == 1 and not results[0]["files"].keys() & extra["files"].keys())
        results[0]["files"].update(extra["files"])
    return results


def collect_delivery(prepared, receipt):
    """Call after closing the request's MCP connection. Both arguments come from the trusted host."""
    try:
        _require(prepared.get("status") == "ready" and isinstance(receipt, dict))
        config = local_file(prepared["mcp_config"])
        work = config.parent
        _require(config.name == "mcp.json" and digest(config) == prepared["mcp_sha256"])
        command = _read(config)["mcpServers"]["scene_router"]["args"]
        args = dict(zip(command[3::2], command[4::2], strict=True))
        question = work / "question.txt"
        _require(args["--question-file"] == str(question) and local_file(question) == question)
        checksum = digest(question)
        _require(args["--question-sha256"] == checksum)
        if prepared["task_id"] == "T01":
            deliveries = _building(work, args, checksum, receipt)
        else:
            deliveries = _legacy(work, args, checksum, prepared, receipt)
        return {"status": "verified", "task_id": prepared["task_id"], "deliveries": deliveries}
    except (KeyError, OSError, TypeError, ValueError, AttributeError, RuntimeError):
        return {"status": "withheld", "reason_code": "missing_or_unverified_delivery", "deliveries": []}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--prepared", type=Path, required=True, help="Private host output from prepare_upload")
    parser.add_argument("--receipt", type=Path, required=True, help="Actual final MCP structuredContent")
    args = parser.parse_args()
    try:
        result = collect_delivery(_read(local_file(args.prepared)), _read(local_file(args.receipt)))
    except (OSError, ValueError, RuntimeError):
        result = {"status": "withheld", "reason_code": "invalid_host_receipt", "deliveries": []}
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] == "verified" else 2


if __name__ == "__main__":
    raise SystemExit(main())
