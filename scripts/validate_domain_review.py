"""Check the domain service, managed workflow and original ReAct against real MCP."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_framework.building_review import run_building_review
from agent_framework.lagent_agent import DeepSeekChat, run_agent
from agent_framework.mcp_bridge import MCPBridge, load_services


def result_path(result, kind):
    return next(item["path"] for item in result["artifacts"] if item["kind"] == kind)


def run(args):
    experiment = args.summary.resolve().parent
    output = experiment / "mcp-verification" / uuid4().hex[:8]
    services = load_services(ROOT / "configs/agent/services.json", "domain_review,tinycd,tinycd_whu")
    bridge = MCPBridge(services, output, device=args.device)
    bridge.discover()
    assert not bridge.discovery_errors, bridge.discovery_errors
    with (experiment / "per_sample.csv").open(encoding="utf-8-sig", newline="") as stream:
        dynamic_rows = [row for row in csv.DictReader(stream) if row["strategy"] == "dynamic"]
    sample = next(row["sample"] for row in dynamic_rows if row["accepted"] == "True")
    protocol = json.loads((experiment / "split.json").read_text(encoding="utf-8"))
    source = Path(protocol["source_protocol"]["data_root"]) / "test"
    before, after = str(source / "A" / sample), str(source / "B" / sample)
    result = run_building_review(bridge, before, after, "levir-mci")
    assert result["status"] == "candidate_ready", result
    assert result["mask"] and result["selected_tool"] == "rs_tinycd_detect_buildings", result
    (output / "building_review.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    def call(tool, **kwargs):
        response = bridge.invoke(tool, dict(kwargs, output_dir=str(output / "artifacts")))
        assert response["ok"], response
        return response["result"]

    assert call("rs_search_dataset", query="LEVIR-MCI", task_id="T01")["diagnostics"]["matches"] >= 1
    assert call("rs_search_model", query="TinyCD", task_id="T01")["diagnostics"]["matches"] >= 2
    first = str(experiment / "predictions/rs_tinycd_detect_buildings" / sample)
    second = str(experiment / "predictions/rs_tinycd_whu_detect_buildings" / sample)
    comparison = call("rs_compare_predictions", first_mask=first, second_mask=second)
    assert Path(result_path(comparison, "disagreement")).is_file()
    lab = call("rs_score_label_masks", prediction_path=first, ground_truth_path=first, class_ids=[0, 1])
    assert lab["diagnostics"]["miou"] == 1
    profile = next(item["result"] for item in bridge.invocations if item["tool"] == "rs_analyze_image_pair")
    unknown = call("rs_route_building_change", profile_path=result_path(profile, "run_record"),
                   available_tools=list(bridge.tools))
    assert unknown["diagnostics"]["primary"] is None
    single = call("rs_route_building_change", profile_path=result_path(profile, "run_record"),
                  dataset_id="levir-mci", available_tools=[])
    assert single["diagnostics"]["primary"] is None

    backup_sample = next(row["sample"] for row in dynamic_rows if row["calls"] == "2")
    before_backups = len(bridge.invocations)
    manual = run_building_review(bridge, source / "A" / backup_sample, source / "B" / backup_sample, "levir-mci")
    models = [row["tool"] for row in bridge.invocations[before_backups:]
              if row["tool"] in ("rs_tinycd_detect_buildings", "rs_tinycd_whu_detect_buildings")]
    assert manual["status"] == "manual_review" and len(models) == 2 and manual["disagreement"], manual
    (output / "secondary_review.json").write_text(json.dumps(manual, indent=2), encoding="utf-8")

    react = None
    if args.live:
        from agent_framework.credentials import read_saved_key
        key = os.environ.get("DEEPSEEK_API_KEY", "").strip() or read_saved_key()
        if not key:
            raise RuntimeError("Saved DeepSeek key required for live routing verification")
        live = MCPBridge(services, output / "lagent", device=args.device)
        live.tools = bridge.tools
        context = {"input_paths_on_server": {"image_before": before, "image_after": after},
                   "declared_dataset_id": "levir-mci", "available_tools": list(bridge.tools)}
        question = ("这是 levir-mci 的一对真实 RGB 图。请先做影像画像，再根据实际路由结果选择"
                    "一个建筑变化模型完成检测，然后检查预测 Mask。没有触发复核条件时不调用第二模型。")
        response = run_agent(question, DeepSeekChat(key), live, context=json.dumps(context, ensure_ascii=False),
                             require_tool=True, max_calls=7, max_turns=10)
        invoked = [entry["tool"] for entry in live.invocations if entry["ok"]]
        expected = ["rs_analyze_image_pair", "rs_route_building_change",
                    "rs_tinycd_detect_buildings", "rs_evaluate_result"]
        filtered = [name for name in invoked if name in expected or name == "rs_tinycd_whu_detect_buildings"]
        react = {"passed": response["status"] == "completed" and filtered == expected,
                 "successful_tools": invoked, "record": str(live.run_dir / "agent_result.json")}
    summary = {"managed_workflow_passed": True, "schema_discovered_tools": len(bridge.tools),
               "new_operations_called": sorted({row["tool"] for row in bridge.invocations
                                                if bridge.tools[row["tool"]]["server"] == "domain_review"}),
               "unknown_dataset_stops": True, "unavailable_detector_stops": True,
               "one_secondary_with_disagreement_mask": True,
               "live_lagent": react, "evidence": str(output)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if not react or react["passed"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cuda")
    parser.add_argument("--live", action="store_true")
    raise SystemExit(run(parser.parse_args()))
