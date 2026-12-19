"""Managed Scene C workflow for a native RGB256 building-change image pair."""
import json
from pathlib import Path

from agent_framework.building_review import run_building_review
from agent_framework.m3_window import prepare_window, digest


def artifact_path(result, kind):
    return next(item["path"] for item in result["artifacts"] if item["kind"] == kind)


class ReviewStopped(Exception):
    """A stop with no accepted change mask."""


def run_scene_review(bridge, before, after, dataset_id="", *, max_calls=14, confirm_alignment=False,
                     m3_window=None, allow_m3_repair=False, routing_evidence_path=""):
    if max_calls < 1:
        raise ValueError("max_calls must be positive")
    before, after = (str(Path(path).resolve()) for path in (before, after))
    images = {"image_before": before, "image_after": after}
    output = bridge.run_dir / "artifacts"
    trace = {"status": "manual_review", "reason": None, "selected_tool": None,
             "input": {**images, "dataset_id": dataset_id, "caller_confirmed_alignment": confirm_alignment},
             "max_calls": max_calls, "stages": [], "mask": None, "valid_region": None}
    budget_exhausted = False
    pinned = {}

    def check_scope():
        if any(digest(path) != expected for path, expected in pinned.items()):
            raise ReviewStopped("m3_artifact_changed")

    def invoke(tool, arguments):
        nonlocal budget_exhausted
        if len(trace["stages"]) >= max_calls:
            budget_exhausted = True
            return {"ok": False, "error": "call_budget_exhausted"}
        if tool not in bridge.tools:
            raise ReviewStopped(f"tool_unavailable: {tool}")
        check_scope()
        record = bridge.invoke(tool, arguments)
        check_scope()
        trace["stages"].append({"tool": tool, "ok": record["ok"],
                                "elapsed_seconds": record.get("elapsed_seconds"),
                                "error": record.get("error")})
        return record

    def call(tool, **kwargs):
        result = invoke(tool, {**kwargs, "output_dir": str(output)})
        if not result["ok"]:
            if budget_exhausted:
                raise ReviewStopped("call_budget_exhausted")
            raise ReviewStopped(f"{tool}: {result['error']}")
        return result["result"]

    try:
        if routing_evidence_path:
            reference = str(Path(routing_evidence_path).resolve(strict=True))
            pinned[reference] = digest(reference)
            trace["experimental_reference"] = {"path": reference, "sha256": pinned[reference]}
        if m3_window is not None:
            if confirm_alignment:
                raise ReviewStopped("m3_window_requires_independent_verification")
            verified, evidence = prepare_window(invoke, images, m3_window, output, allow_repair=allow_m3_repair)
            trace["geometry"] = evidence
            if verified is None:
                raise ReviewStopped(evidence["reason"])
            pinned.update({before: evidence["source_sha256"][0], after: evidence["source_sha256"][1],
                           evidence["receipt"]: evidence["receipt_sha256"]})
            images = verified
            before, after = images["image_before"], images["image_after"]
            pinned.update({before: evidence["verified_sha256"][0], after: evidence["verified_sha256"][1]})
        grid = call("rs_inspect_pair_grid", **images)["diagnostics"]
        trace["grid"] = grid
        for meta in (grid["before"], grid["after"]):
            if (meta["width"], meta["height"], meta["bands"], set(meta["dtype"])) != (256, 256, 3, {"uint8"}):
                raise ReviewStopped("requires_native_rgb256")
            if meta["crs"] or any(value is not None for value in meta["nodata"]):
                raise ReviewStopped("requires_pixel_grid_and_fully_valid_input")
        if not grid["same_grid_metadata"]:
            raise ReviewStopped("grid_metadata_disagree")
        quality = call("rs_check_image_quality", **images)
        trace["quality_record"] = artifact_path(quality, "quality_measurements")
        flags = quality["diagnostics"]["heuristic_flags"]
        trace["quality_flags"] = flags
        if any(flag.endswith(".low_texture_or_constant") for flag in flags):
            raise ReviewStopped("insufficient_texture")
        alignment = (trace["geometry"] if m3_window is not None else
                     call("rs_check_image_alignment", **images)["diagnostics"])
        trace["alignment"] = alignment
        if alignment["status"] == "refused":
            raise ReviewStopped("alignment_refused")
        if alignment["status"] == "misaligned":
            registered = call("rs_correct_image_registration", **images)
            trace["registration"] = registered["diagnostics"]
            trace["registration_artifacts"] = registered["artifacts"]
            if registered["diagnostics"]["status"] not in {"registered", "noop"}:
                raise ReviewStopped("registration_failed")
            trace["corrected_valid_mask"] = artifact_path(registered, "valid_mask")
            if not registered["diagnostics"]["direct_full_valid_detector_input"]:
                raise ReviewStopped("registration_created_partial_coverage")
            after = artifact_path(registered, "registered_image")
            images["image_after"] = after
            rechecked = call("rs_check_image_alignment", **images)["diagnostics"]
            trace["alignment_after_registration"] = rechecked
            if rechecked["status"] != "aligned":
                raise ReviewStopped("registration_recheck_inconclusive")
        elif alignment["status"] == "unknown" and not confirm_alignment:
            raise ReviewStopped("alignment_not_confirmed")

        trace["processed_input"] = images
        trace["valid_region"] = {"bbox": [0, 0, 256, 256], "reference": before,
                                 "source": "fully_valid_native_input_contract"}
        building = run_building_review(bridge, before, after, dataset_id, invoke=invoke, inspect_regions=True,
                                       routing_evidence_path=routing_evidence_path,
                                       confirm_alignment=confirm_alignment)
        trace["building_review"] = building
        trace["selected_tool"] = building["selected_tool"]
        trace["initial_mask"] = building["mask"]
        if budget_exhausted:
            raise ReviewStopped("call_budget_exhausted")
        if building["status"] != "candidate_ready":
            raise ReviewStopped(building.get("reason") or "candidate_needs_review")

        request = bridge.run_dir / "statistics_request.json"
        request.write_text(json.dumps({
            "questions": {"building": ["pixels", "regions"]},
            "inputs": {"building": {"scheme": "tinycd", "mask": building["mask"], "fully_valid": True}},
        }, indent=2), encoding="utf-8")
        stats = call("rs_summarize_change_statistics", analysis_manifest=str(request))
        trace["statistics"] = stats["diagnostics"]["building"]
        trace["statistics_record"] = artifact_path(stats, "change_statistics")
        trace["status"] = "candidate_ready"
        trace["mask"] = building["mask"]
    except (ReviewStopped, ValueError, OSError, KeyError, TypeError) as stop:
        trace["reason"] = str(stop)
    return trace
