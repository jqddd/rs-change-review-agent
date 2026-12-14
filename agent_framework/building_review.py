"""Bounded workflow shared by the CLI and the evaluation policy."""
from pathlib import Path


def review_trigger(state):
    return state in {"all_foreground", "all_background", "no_valid_pixels", "inference_failed"}


def run_building_review(bridge, before, after, dataset_id="", allow_trial=False, *,
                        invoke=None, inspect_regions=False, routing_evidence_path="",
                        confirm_alignment=False, max_calls=None):
    """Use the discovered MCP tools and record all calls through the normal bridge."""
    output = bridge.run_dir / "artifacts"
    invoke = invoke or bridge.invoke
    trace = {"status": "manual_review", "selected_tool": None, "mask": None,
             "secondary_mask": None, "disagreement": None, "calls": 0}

    def call(tool, **kwargs):
        if max_calls is not None and trace["calls"] >= max_calls:
            trace.update(status="budget_exhausted", reason="call_budget_exhausted")
            return None
        if tool not in bridge.tools:
            trace["reason"] = f"tool_unavailable: {tool}"
            return None
        trace["calls"] += 1
        record = invoke(tool, dict(kwargs, output_dir=str(output)))
        if not record["ok"]:
            trace["reason"] = record["error"]
            return None
        return record["result"]

    def artifact(result, kind):
        return next(item["path"] for item in result["artifacts"] if item["kind"] == kind)

    profile = call("rs_analyze_image_pair", image_before=str(Path(before).resolve()),
                   image_after=str(Path(after).resolve()))
    if profile is None:
        return trace
    profile_path = artifact(profile, "run_record")
    trace["image_profile"] = profile_path
    trace["alignment_status"] = profile["diagnostics"]["alignment"]["status"]
    if trace["alignment_status"] != "aligned" and not (
            trace["alignment_status"] == "unknown" and confirm_alignment):
        trace["reason"] = "alignment_not_confirmed_or_failed"
        return trace
    matching = call("rs_match_dataset", profile_path=profile_path, task_id="T01")
    trace["dataset_matching"] = matching["diagnostics"] if matching else None
    available_tools = list(bridge.tools)
    if "rs_select_change_tools" in bridge.tools:
        selection = call("rs_select_change_tools", task_id="T01", profile_path=profile_path,
                         dataset_id=dataset_id, available_tools=available_tools)
        if selection is None:
            return trace
        trace["tool_selection"] = selection["diagnostics"]
        trace["tool_selection_record"] = artifact(selection, "run_record")
        available_tools = selection["diagnostics"]["compatible_tools"]
    routing_options = {"reference_evidence_path": str(Path(routing_evidence_path).resolve())} if routing_evidence_path else {}
    route = call("rs_route_building_change", profile_path=profile_path, dataset_id=dataset_id,
                 available_tools=available_tools, allow_trial=allow_trial, **routing_options)
    if route is None:
        return trace
    decision = route["diagnostics"]
    trace["route"] = decision
    primary = decision["primary"]
    if primary is None:
        trace["reason"] = decision.get("reason", "no_automatic_selection")
        return trace
    image_paths = {"image_before": str(Path(before).resolve()), "image_after": str(Path(after).resolve())}

    def detect(candidate):
        result = call(candidate["tool"], **image_paths)
        if result and result["provenance"].get("weight_sha256") != candidate["checkpoint_sha256"]:
            trace["reason"] = "runtime_checkpoint_differs_from_route"
            return None
        return result

    trace["selected_tool"] = primary["tool"]
    result = detect(primary)
    if trace["status"] == "budget_exhausted":
        return trace
    assessment = None
    if result:
        trace["mask"] = artifact(result, "mask_label")
        trace["provenance"] = result["provenance"]
        assessment = call("rs_evaluate_result", prediction_path=trace["mask"],
                          reference_image=image_paths["image_before"])
        if trace["status"] == "budget_exhausted":
            return trace
    if result is None:
        state = "inference_failed"
    else:
        state = assessment["diagnostics"]["state"] if assessment else "review_failed"
    trace["mask_state"] = state
    suspect = False
    if state == "nondegenerate" and inspect_regions:
        review = call("rs_review_change_mask", mask_path=trace["mask"], fully_valid=True)
        if review is None:
            return trace
        trace["region_review"] = artifact(review, "mask_review_report")
        trace["region_diagnostics"] = review["diagnostics"]
        suspect = bool(review["diagnostics"]["suspect_regions"])
    if state == "nondegenerate" and not suspect:
        trace["status"] = "candidate_ready"
        return trace
    trace["reason"] = "small_regions_require_review" if suspect else state
    backup = decision["secondary"]
    if backup is None or not (suspect or review_trigger(state)):
        return trace
    second = detect(backup)
    if second:
        trace["secondary_tool"] = backup["tool"]
        trace["secondary_mask"] = artifact(second, "mask_label")
        if trace["mask"]:
            comparison = call("rs_compare_predictions", first_mask=trace["mask"],
                              second_mask=trace["secondary_mask"])
            if comparison:
                trace["disagreement"] = artifact(comparison, "disagreement")
                trace["comparison"] = comparison["diagnostics"]
    return trace
