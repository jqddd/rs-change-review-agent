"""Original Lagent policy evaluation over verified, precomputed model predictions."""
import json
import os
import argparse
import shutil
import re
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from agent_framework.domain_registry import ROOT, digest as sha256_file, read_json


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def policy_row(sample, strategy, tool, selected, calls, model_seconds, scheduler_seconds, reason):
    return {"dataset_id": sample["dataset_id"], "id": sample["id"], "strategy": strategy,
            "selected_tool": tool, "accepted": selected is not None, "model_calls": calls,
            "model_seconds": model_seconds, "scheduler_seconds": scheduler_seconds,
            "estimated_inference_and_scheduler_seconds": model_seconds + scheduler_seconds, "reason": reason,
            **({key: selected[key] for key in ("tp", "fp", "fn", "tn")} if selected else {})}


def parse_decision(text):
    """Read explicit decision fields while retaining explanatory-format deviations."""
    text = text.strip()
    fenced = text.startswith("```json")
    if fenced:
        text = text[7:].strip()
        if text.endswith("```"):
            text = text[:-3].strip()
    mode = "fenced_json" if fenced else "strict_json"
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        starts = list(re.finditer(r'\{\s*"status"\s*:', text))
        if len(starts) != 1:
            raise ValueError("No unique explicit decision object")
        segment = text[starts[0].start():]
        try:
            result, _ = json.JSONDecoder().raw_decode(segment)
            mode = "json_prefix_with_explanation" if starts[0].start() == 0 else "json_embedded_in_explanation"
        except json.JSONDecodeError:
            # Windows paths in the explanation sometimes contain invalid JSON
            # escapes. Recover only the two exact control fields at the start.
            match = re.match(r'^\{\s*"status"\s*:\s*"(candidate_ready|manual_review)"\s*,\s*'
                             r'"selected_tool"\s*:\s*(null|"rs_[a-z0-9_]+")\s*,\s*"reason"\s*:', segment)
            if match is None:
                raise ValueError("No unambiguous decision object")
            result = {"status": match[1], "selected_tool": json.loads(match[2]),
                      "reason": "explicit_decision_fields_recovered; inspect original explanation"}
            mode = "recovered_fields_from_malformed_explanation"
    if not isinstance(result, dict) or result.get("status") not in {"candidate_ready", "manual_review"}:
        raise ValueError("Unknown decision status")
    tool = result.get("selected_tool")
    if tool is not None and (not isinstance(tool, str) or re.fullmatch(r"rs_[a-z0-9_]+", tool) is None):
        raise ValueError("Invalid selected tool")
    if result["status"] == "candidate_ready" and tool is None:
        raise ValueError("An accepted candidate requires an explicit tool")
    return result, mode


def assess_decision(response, invocations, predictions, key):
    successful = [r for r in invocations if r["ok"] and r["tool"] in predictions]
    try:
        decision, mode = parse_decision(response["response"])
        chosen, reason = decision.get("selected_tool"), decision.get("reason", "unspecified")
        if response["status"] != "completed":
            return chosen, None, "agent_execution_incomplete", mode
        if decision["status"] == "manual_review":
            return chosen, None, reason, mode
        if not successful or chosen != successful[0]["tool"]:
            return chosen, None, "selected_tool_has_no_matching_primary_call", mode
        candidate = predictions[chosen][key]
        primary_path = next(a["path"] for a in successful[0]["result"]["artifacts"] if a["kind"] == "mask_label")
        evaluated = any(r["ok"] and r["tool"] == "rs_evaluate_result"
                        and Path(r["arguments"]["prediction_path"]).resolve() == Path(primary_path).resolve()
                        and r["result"]["diagnostics"].get("state") == "nondegenerate" for r in invocations)
        if evaluated and 0 < candidate["predicted_pixels"] < candidate["total_pixels"]:
            return chosen, candidate, reason, mode
        return chosen, None, "acceptance_contract_not_satisfied", mode
    except (KeyError, TypeError, ValueError, AttributeError, StopIteration):
        return None, None, "invalid_final_decision", "invalid"


class PredictionReplay:
    """Experiment-only action backend. Model masks come from completed native inference."""

    def __init__(self, study, sample, predictions, eligible, run_dir, comparisons):
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.study, self.sample, self.predictions = study, sample, predictions
        self.comparisons = comparisons
        self.invocations, self.produced = [], {}
        self.model_attempts = 0
        self.key = sample["dataset_id"], sample["id"]
        base = {"type": "object", "properties": {"image_before": {"type": "string"},
                "image_after": {"type": "string"}, "output_dir": {"type": "string"}},
                "required": ["image_before", "image_after", "output_dir"]}
        self.tools = {tool: {"name": tool, "description": "Retrieve this frozen model's actual binary building prediction for the supplied study image pair. Prediction replay for policy evaluation.",
                            "input_schema": base, "capabilities": [], "result_contract": "rs_inference"} for tool in eligible}
        self.tools["rs_evaluate_result"] = {"name": "rs_evaluate_result", "description": "Inspect one produced binary mask, report foreground pixels and degeneracy. Requires the study T1 as reference_image.",
            "input_schema": {"type": "object", "properties": {"prediction_path": {"type": "string"}, "reference_image": {"type": "string"}, "output_dir": {"type": "string"}},
                             "required": ["prediction_path", "reference_image", "output_dir"]}, "capabilities": []}
        self.tools["rs_compare_predictions"] = {"name": "rs_compare_predictions", "description": "Compare two masks already produced in this trial. Return disagreement pixels. Does not identify the correct mask.",
            "input_schema": {"type": "object", "properties": {"first_mask": {"type": "string"}, "second_mask": {"type": "string"}, "output_dir": {"type": "string"}},
                             "required": ["first_mask", "second_mask", "output_dir"]}, "capabilities": []}

    def invoke(self, tool, arguments):
        started = perf_counter()
        record = {"tool": tool, "arguments": arguments, "execution_mode": "verified_prediction_replay"}
        try:
            directory = Path(arguments["output_dir"]) / uuid4().hex[:8]
            if not directory.resolve().is_relative_to(self.run_dir.resolve()):
                raise ValueError("Output must stay in this experiment trial")
            directory.mkdir(parents=True)
            artifacts = []
            provenance = {"execution_mode": "verified_prediction_replay"}
            if tool in self.predictions:
                self.model_attempts += 1
                if len(self.produced) >= self.study["secondary_budget"] + 1:
                    raise ValueError("Model-call budget exhausted")
                if self.produced:
                    if tool in {row[0] for row in self.produced.values()}:
                        raise ValueError("Secondary must use a different compatible model")
                    previous = next(iter(self.produced.values()))[1]
                    if 0 < previous["predicted_pixels"] < previous["total_pixels"]:
                        raise ValueError("Secondary requires a degenerate primary or an execution failure")
                for phase, key in (("before", "image_before"), ("after", "image_after")):
                    if Path(arguments[key]).resolve() != Path(self.sample["files"][phase]).resolve():
                        raise ValueError("Only the current study pair may be requested")
                result = self.predictions[tool][self.key]
                if sha256_file(result["mask"]) != result["mask_sha256"]:
                    raise ValueError("Frozen native model prediction changed")
                path = directory / "mask_label.png"
                shutil.copyfile(result["mask"], path)
                self.produced[str(path)] = (tool, result)
                artifacts = [{"kind": "mask_label", "path": str(path)}]
                findings = {"changed_pixels": result["predicted_pixels"], "total_pixels": result["total_pixels"]}
                provenance.update(source_prediction=result["mask"], source_prediction_sha256=result["mask_sha256"])
            elif tool == "rs_evaluate_result":
                path = str(Path(arguments["prediction_path"]))
                if path not in self.produced or Path(arguments["reference_image"]).resolve() != Path(self.sample["files"]["before"]).resolve():
                    raise ValueError("Expected a produced mask and the current T1 image")
                values = self.produced[path][1]
                pixels, total = values["predicted_pixels"], values["total_pixels"]
                findings = {"state": "all_background" if pixels == 0 else "all_foreground" if pixels == total else "nondegenerate",
                            "foreground_pixels": pixels, "valid_pixels": total}
            else:
                a, b = (str(Path(arguments[name])) for name in ("first_mask", "second_mask"))
                if a not in self.produced or b not in self.produced:
                    raise ValueError("Comparison requires two masks produced in this trial")
                first, second = sorted((self.produced[a][0], self.produced[b][0]))
                key = json.dumps([*self.key, first, second])
                findings = {"disagreement_pixels": self.comparisons[key] if first != second else 0}
            path = directory / "result.json"
            artifacts.append({"kind": "run_record", "path": str(path)})
            payload = {"run_id": directory.name, "summary": tool, "artifacts": artifacts, "diagnostics": findings,
                       "warnings": ["Verified prediction replay, not fresh live MCP inference"],
                       "provenance": provenance, "elapsed_seconds": perf_counter()-started}
            write_json(path, payload)
            record.update(ok=True, result=payload)
        except (ValueError, KeyError, OSError) as exc:
            record.update(ok=False, error=str(exc))
        record["elapsed_seconds"] = perf_counter() - started
        self.invocations.append(record)
        write_json(self.run_dir / "invocations.json", self.invocations)
        return record


def evaluate_llm(study, predictions, references, profiles, out, comparisons):
    from agent_framework.credentials import read_saved_key
    from agent_framework.lagent_agent import DeepSeekChat, run_agent

    key = os.environ.get("DEEPSEEK_API_KEY", "").strip() or read_saved_key()
    if not key:
        raise RuntimeError("Saved/environment DeepSeek credential unavailable; offline results are retained")
    llm = DeepSeekChat(key, model=study["llm_model"], timeout=90)
    rows, metadata = [], []
    test = [s for s in study["samples"] if s["role"] == "evaluation"]
    for position, sample in enumerate(test, 1):
        name = sample["dataset_id"] + "-" + sample["id"]
        directory = out / "llm" / name
        completed = directory / "policy_row.json"
        if completed.is_file():
            saved = read_json(completed)
            if saved["study_sha256"] != sha256_file(out / "study.json"):
                raise ValueError("LLM resume study mismatch")
            prior = read_json(directory / "agent_result.json")
            chosen, selected, reason, parsing = assess_decision(prior, prior["invocations"], predictions,
                                                               (sample["dataset_id"], sample["id"]))
            rows.append(policy_row(sample, "llm_agent", chosen, selected, saved["row"]["model_calls"],
                                   saved["row"]["model_seconds"], saved["row"]["scheduler_seconds"], reason))
            metadata.append(dict(saved["metadata"], accepted=selected is not None, decision_parsing=parsing))
            continue
        inspection = profiles[(sample["dataset_id"], sample["id"])]
        route = inspection["route"]
        eligible = [row["tool"] for row in route["candidates"] if row["status"] == "measured_candidate"]
        bridge = PredictionReplay(study, sample, predictions, eligible, directory, comparisons)
        reference = [{"tool": r["tool"], "reference_f1": r["metrics"]["f1"], "mean_inference_seconds": r["mean_inference_seconds"]}
                     for r in references if r["dataset_id"] == sample["dataset_id"]]
        context = {"input_paths_on_server": {"image_before": sample["files"]["before"], "image_after": sample["files"]["after"]},
                   "fixed_output_directory": str(directory / "artifacts"),
                   "declared_dataset_id": sample["dataset_id"], "reference_measurements": reference,
                   "alignment_status": inspection["profile"]["alignment"]["status"], "available_tools": list(bridge.tools),
                   "upstream_input_checks": {"compatible_rgb_pair": inspection["profile"]["compatible_rgb_pair"],
                       "native_size": inspection["profile"]["before"]["size"],
                       "known_alignment_failure": inspection["profile"]["alignment"]["status"] in ("misaligned", "refused"),
                       "shared_gate_passed": inspection["profile"]["compatible_rgb_pair"] and inspection["profile"]["alignment"]["status"] not in ("misaligned", "refused"),
                       "scope": "Shared experiment gate permits native RGB256 without a confirmed alignment failure. Unknown alignment is retained as a limitation. Upstream checks have already run outside this action catalog."},
                   "reference_f1_floor": study["reference_f1_floor"], "model_call_budget": 2,
                   "evidence_scope": study["scope"], "prediction_execution": "Verified native prediction replay for policy comparison"}
        question = ("依据提供的同协议参考集成绩选择建筑变化主模型，优先参考F1，精度相同时优先更低耗时。"
                    "上游输入检查已完成，结果在upstream_input_checks。按本轮共同策略，shared_gate_passed为true时允许候选推理，unknown配准作为限制保留。输出使用fixed_output_directory。"
                    f"只有通过输入检查且参考F1至少{study['reference_f1_floor']}的模型可选，否则转人工。请实际获取预测并调用rs_evaluate_result检查。"
                    "主结果全背景、全前景或失败时可以调用至多一个备选，保留候选并转人工。"
                    "最终用JSON对象回答，字段status为candidate_ready或manual_review，selected_tool为实际主工具名或null，reason为简短原因。"
                    +study.get('reference_policy',''))
        started = perf_counter()
        response = run_agent(question, llm, bridge, context=json.dumps(context, ensure_ascii=False),
                             require_tool=False, max_calls=study["llm_max_calls"], max_turns=study["llm_max_turns"])
        scheduler_seconds = perf_counter() - started + inspection["seconds"]
        successful = [r for r in bridge.invocations if r["ok"] and r["tool"] in predictions]
        model_seconds = sum(predictions[r["tool"]][bridge.key]["inference_seconds"] for r in successful)
        chosen, selected, reason, parsing = assess_decision(response, bridge.invocations, predictions, bridge.key)
        row = policy_row(sample, "llm_agent", chosen, selected, len(successful), model_seconds, scheduler_seconds, reason)
        meta = {"sample": name, "execution_status": response["status"], "model_attempts": bridge.model_attempts,
                "accepted": selected is not None, "agent_record": str(directory / "agent_result.json"), "decision_parsing": parsing}
        write_json(completed, {"study_sha256": sha256_file(out / "study.json"), "row": row, "metadata": meta})
        rows.append(row)
        metadata.append(meta)
        print("LLM", position, "/", len(test), name, row["accepted"], flush=True)
    return {"model": study["llm_model"], "cases": metadata, "execution_mode": "real DeepSeek + original Lagent + verified prediction replay"}, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study_dir", type=Path)
    parser.add_argument("--rescore", action="store_true", help="Re-read saved decisions without new API requests")
    parser.add_argument("--output-dir", type=Path, help="Fresh context trial directory, retaining the original records")
    args = parser.parse_args()
    directory = args.study_dir.resolve()
    if args.output_dir:
        target = args.output_dir.resolve()
        if target == directory:
            parser.error("Fresh context output must differ from the source study")
        target.mkdir(parents=True, exist_ok=True)
        for name in ("study.json", "llm_input.json", "rule_profiles.json"):
            shutil.copyfile(directory / name, target / name)
        write_json(target / "context_revision.json", {"source": str(directory),
                   "change": "Explicit upstream shared input gate and fixed output directory. Data, native model predictions, references, model budget and acceptance rules retained."})
        directory = target
    data = read_json(directory / "llm_input.json")
    predictions = {tool: {(row["dataset_id"], row["id"]): row for row in values}
                   for tool, values in data["predictions"].items()}
    profiles = {(row["dataset_id"], row["id"]): row for row in read_json(directory / "rule_profiles.json")}
    study = read_json(directory / "study.json")
    if args.rescore:
        original = directory / "llm_rows_strict.json"
        if not original.is_file():
            shutil.copyfile(directory / "llm_rows.json", original)
        rows, cases = [], []
        for sample in study["samples"]:
            if sample["role"] != "evaluation":
                continue
            key = sample["dataset_id"], sample["id"]
            path = directory / "llm" / (key[0] + "-" + key[1]) / "policy_row.json"
            saved = read_json(path)
            if saved["study_sha256"] != sha256_file(directory / "study.json"):
                raise ValueError("Saved trial study mismatch")
            response = read_json(path.parent / "agent_result.json")
            chosen, selected, reason, mode = assess_decision(response, response["invocations"], predictions, key)
            row = policy_row(sample, "llm_agent", chosen, selected, saved["row"]["model_calls"],
                             saved["row"]["model_seconds"], saved["row"]["scheduler_seconds"], reason)
            meta = dict(saved["metadata"], accepted=selected is not None, decision_parsing=mode)
            rows.append(row)
            cases.append(meta)
        summary = {"model": study["llm_model"], "cases": cases,
                   "execution_mode": "real DeepSeek + original Lagent + verified prediction replay",
                   "decision_processing": "Re-read original answers with explicit decision recovery; original strict results retained in llm_rows_strict.json"}
    else:
        summary, rows = evaluate_llm(study, predictions, data["references"], profiles, directory, data["comparisons"])
    write_json(directory / "llm_rows.json", {"study_sha256": sha256_file(directory / "study.json"), "summary": summary, "rows": rows})
