"""Fresh MCP verification for seven-model experimental routing and MCI binary output."""
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
from agent_framework.building_review import run_building_review
from agent_framework.mcp_bridge import MCPBridge, load_services
from agent_framework.domain_registry import read_json


def main():
    trial = ROOT / "reports/building-selection-20261207/seven-candidates-v1"
    out = ROOT / "outputs/building-seven-validation" / uuid4().hex[:8]
    bridge = MCPBridge(load_services(ROOT / "configs/agent/services.json",
        "domain_review,tinycd,tinycd_whu,snunet,bit,changeformer_levir,ddpm_cd,mci_road"), out,
        device="cuda", startup_timeout=120, tool_timeout=240)
    bridge.discover()
    assert not bridge.discovery_errors, bridge.discovery_errors
    study = read_json(trial / "study.json")
    sample = next(s for s in study["samples"] if s["dataset_id"] == "levir-mci" and s["id"] == "test_000237.png")
    review = run_building_review(bridge, sample["files"]["before"], sample["files"]["after"], "levir-mci",
                                 routing_evidence_path=str(trial / "reference_evidence.json"))
    expected = max((r for r in read_json(trial / "reference_evidence.json")["entries"] if r["dataset_id"] == "levir-mci"),
                   key=lambda r: r["metrics"]["f1"])["tool"]
    assert review["status"] == "candidate_ready" and review["selected_tool"] == expected, review
    (out / "experimental_building_review.json").write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")
    record = bridge.invoke("rs_mci_detect_buildings", {"image_before": sample["files"]["before"],
        "image_after": sample["files"]["after"], "output_dir": str(out / "artifacts")})
    assert record["ok"], record
    mask = next(a["path"] for a in record["result"]["artifacts"] if a["kind"] == "mask_label")
    saved = next(r["mask"] for r in read_json(trial / "mci.json")["rows"] if r["dataset_id"] == "levir-mci" and r["id"] == sample["id"])
    assert np.array_equal(np.asarray(Image.open(mask)), np.asarray(Image.open(saved)))
    index = len(bridge.invocations)
    unknown = next(s for s in study["samples"] if s["dataset_id"] == "valaiscd" and s["role"] == "evaluation")
    default = run_building_review(bridge, unknown["files"]["before"], unknown["files"]["after"], "valaiscd")
    assert default["status"] == "manual_review" and default["selected_tool"] is None, default
    detection_calls = [r["tool"] for r in bridge.invocations[index:] if r["tool"] in {s["tool"] for s in study["models"].values()}]
    assert not detection_calls
    summary = {"passed": True, "discovered_tools": len(bridge.tools), "experimental_primary": expected,
               "experimental_workflow": str(out / "experimental_building_review.json"),
               "mci_binary_matches_native_prediction": True, "default_valais_stopped_before_inference": True,
               "scope": "Fresh live MCP inference and routing, no LLM replay"}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
