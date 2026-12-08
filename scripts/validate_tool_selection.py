"""Validate task selection with existing fixtures and optional real MCP building execution."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_framework.domain_registry import load_registry, read_json
from agent_framework.tool_selection import select_candidates
from algorithms.domain_review import profile_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mcp", action="store_true", help="Also exercise real MCP queries and the building workflow")
    args = parser.parse_args()
    out = ROOT / "reports/tool-selection-20261207" / uuid4().hex[:8]
    out.mkdir(parents=True)
    registry = load_registry()
    tools = sorted({tool for model in registry["models"].values() for tool in model.get("tool_ids", [])})
    pair = ROOT / "work/cdd-building-eval-20261118/test"
    before, after = pair / "A/test_000237.png", pair / "B/test_000237.png"
    profile = profile_pair(str(before), str(after))
    cases = []

    def check(name, task_id, expected, *, manifest_path=None, image_profile=None, **kwargs):
        manifest = read_json(manifest_path) if manifest_path else None
        result = select_candidates(task_id, tools, profile=image_profile, manifest=manifest,
                                   manifest_path=manifest_path, registry=registry, **kwargs)
        assert expected in result["compatible_tools"], (name, result)
        path = out / f"{name}.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        cases.append({"case": name, "task": task_id, "expected": expected, "passed": True, "record": str(path)})
        print(name, "PASS", flush=True)

    for task, expected in (("T01", "rs_tinycd_detect_buildings"), ("T02", "rs_mci_detect_roads"),
                           ("T03", "rs_bifa_sysu_detect_changes"), ("T05", "rs_forestchat_detect_forest_changes")):
        check(task.lower(), task, expected, image_profile=profile)
    semantic = deepcopy(profile)
    # Size is synthetic metadata here; this checks selection, without running a detector.
    semantic["before"]["size"] = semantic["after"]["size"] = [512, 512]
    check("t04-metadata-only", "T04", "rs_mambascd_detect_semantic_changes", image_profile=semantic)
    fixture_tools = {
        6: "rs_dynamicworld_detect_crop_conversions", 7: "rs_sccd_initialize_monitor",
        8: "rs_sentinel1_detect_new_flood", 9: "rs_dnbr_detect_burn_changes", 10: "rs_bbunet_detect_new_landslides",
        11: "rs_changeos_assess_building_damage", 12: "rs_sar_detect_general_changes",
        13: "rs_irg_mcs_detect_heterogeneous_changes", 14: "rs_fc_siam_diff_detect_urban_changes",
        15: "rs_cva_detect_hyperspectral_changes", 16: "rs_cold_detect_historical_breaks",
        17: "rs_m3c2_detect_geometric_changes", 18: "rs_anychange_detect_candidates",
    }
    for number, expected in fixture_tools.items():
        directory = ROOT / "RS-Dataset/mcp-smoke" / f"t{number:02d}"
        manifest = directory / ("manifest.json" if number == 7 else "analysis_manifest.json")
        check(f"t{number:02d}", f"T{number:02d}", expected, manifest_path=manifest)
    extras = read_json(ROOT / "RS-Dataset/mcp-smoke/multidomain/cases.json")
    for name, task in (("worldfloods", "T08"), ("floodvit", "T08"), ("irmad", "T15"), ("c2c", "T17"), ("prithvi_burn_real", "T09")):
        row = next(item for item in extras if item["name"] == name)
        check(name, task, row["tool"], manifest_path=Path(row["args"]["analysis_manifest"]))

    mcp_record, building_record = None, None
    if args.mcp:
        from agent_framework.mcp_bridge import MCPBridge, load_services
        from agent_framework.building_review import run_building_review
        bridge = MCPBridge(load_services(ROOT / "configs/agent/services.json", "domain_review,tinycd,tinycd_whu"),
                           out / "mcp", device="cuda", startup_timeout=60, tool_timeout=180)
        bridge.discover()
        assert not bridge.discovery_errors, bridge.discovery_errors
        response = bridge.invoke("rs_select_change_tools", {"task_id": "T01", "available_tools": list(bridge.tools),
            "image_before": str(before), "image_after": str(after), "dataset_id": "levir-mci", "output_dir": str(bridge.run_dir / "artifacts")})
        assert response["ok"], response
        assert "rs_tinycd_detect_buildings" in response["result"]["diagnostics"]["compatible_tools"]
        mcp_record = next(a["path"] for a in response["result"]["artifacts"] if a["kind"] == "run_record")
        trace = run_building_review(bridge, before, after, "levir-mci")
        assert trace["status"] == "candidate_ready", trace
        assert trace["selected_tool"] in trace["tool_selection"]["compatible_tools"]
        building_record = out / "building_review.json"
        building_record.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {"passed": True, "cases": cases, "mcp_selection_record": mcp_record,
               "building_record": str(building_record) if building_record else None,
               "scope": "Contract screening using registered names and existing mostly synthetic fixtures; T04 uses synthetic size metadata. Optional MCP branch uses discovered live tools and one real LEVIR-MCI pair. No new accuracy or scheduling-gain evaluation."}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
