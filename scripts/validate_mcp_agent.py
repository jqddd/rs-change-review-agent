"""Real MCP inference through original Lagent, with scripted LLM decisions.

This is a local integration test; it is NOT DeepSeek planning/selection evidence.
Run in agent_runtime's locked environment, no API key or network required.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import struct
import sys
from uuid import uuid4
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_framework.mcp_bridge import MCPBridge, load_services
from agent_framework.lagent_agent import run_agent


class ScriptedLLM:
    def __init__(self, calls, bridge):
        self.calls = iter(calls)
        self.bridge = bridge
        self.seen_observations = 0

    def chat(self, messages):
        observations = [item for item in messages if item["role"] == "system"
                        and item["content"].startswith("Response:")]
        self.seen_observations = len(observations)
        call = next(self.calls, None)
        if call:
            name, arguments = call
            return f"Action: {name}\nAction Input: {json.dumps(arguments, ensure_ascii=False)}"
        assert self.bridge.invocations, "No actual tool execution"
        last = self.bridge.invocations[-1]
        assert last["ok"], last.get("error")
        assert observations, "Lagent did not feed the tool result back to the LLM"
        return "Final Answer: " + json.dumps(last["result"], ensure_ascii=False)


def write_rgb_png(path, size=128):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    raw = b"".join(b"\0" + bytes([100, 110, 120]) * size for _ in range(size))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, help="Reuse a previously successful local discovery record; still execute all algorithm cases")
    args = parser.parse_args()
    run_dir = ROOT / "outputs/mcp-agent-validation" / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
    bridge = MCPBridge(load_services(ROOT / "configs/agent/services.json"), run_dir, device="cpu")
    if args.catalog:
        saved = json.loads(args.catalog.read_text(encoding="utf-8"))
        assert not saved["discovery_errors"], "Cannot reuse a failed discovery"
        assert {item["server"] for item in saved["tools"].values()} == set(bridge.services)
        tools = bridge.tools = saved["tools"]
    else:
        tools = bridge.discover()
    assert not bridge.discovery_errors, bridge.discovery_errors
    # A service may expose several independently specified algorithms/actions.
    expected_tools = sum(spec.get('expected_tools', 2 if name in {'sccd_monitor','anychange'} else 1)
                         for name,spec in bridge.services.items())
    assert len(tools) == expected_tools, f"Expected {expected_tools} tools, got {len(tools)}"
    print(f"PASS {'recorded' if args.catalog else 'real'} discovery: {len(bridge.services)} services, {len(tools)} tools", flush=True)
    bad_image = run_dir / "wrong-size.png"
    write_rgb_png(bad_image)
    good_a = str(ROOT / "Multi_change/demo_images/A.png")
    good_b = str(ROOT / "Multi_change/demo_images/B.png")
    tests = [
        ("rgb_error_then_correction", [
            ("rs_tinycd_detect_buildings", {"image_before": str(bad_image), "image_after": str(bad_image)}),
            ("rs_tinycd_detect_buildings", {"image_before": good_a, "image_after": good_b})]),
        ("spectral_manifest", [("rs_dnbr_detect_burn_changes", {
            "analysis_manifest": str(ROOT / "RS-Dataset/mcp-smoke/t09/analysis_manifest.json")})]),
    ]
    results = []
    for name, calls in tests:
        print(f"Running {name}: original Lagent + real MCP + actual algorithm", flush=True)
        case_dir = run_dir / name
        case_dir.mkdir()
        case_bridge = MCPBridge(bridge.services, case_dir, device="cpu")
        case_bridge.tools = tools
        llm = ScriptedLLM(calls, case_bridge)
        result = run_agent("按测试计划实际调用工具并返回结果", llm, case_bridge, require_tool=True)
        assert result["status"] == "completed", result
        assert result["successful_tool_calls"] == 1
        if name == "rgb_error_then_correction":
            assert len(result["invocations"]) == 2
            assert not result["invocations"][0]["ok"]
        assert llm.seen_observations == len(calls)
        results.append({"case": name, "status": "passed", "successful_tool_calls": 1,
                        "record": str(case_dir / "agent_result.json")})
        print(f"PASS {name}", flush=True)
    # Teammate-style generic MCP output: no Mask, no algorithm artifact contract.
    external = MCPBridge({"teammate-fixture": {"command": sys.executable,
        "args": [str(ROOT / "tests/agent/fixture_server.py")]}}, run_dir / "teammate_contract", device="cpu")
    external.discover()
    assert not external.discovery_errors
    result = run_agent("检查接口兼容", ScriptedLLM([("rs_test_probe_metadata", {"value": "contract-ok"})], external),
                       external, require_tool=True)
    assert result["status"] == "completed", result
    # This unparameterized dict fixture has no outputSchema in pinned SDK 1.x;
    # its JSON is delivered as text. Preserve and verify that generic MCP path.
    payload = json.loads(result["invocations"][0]["result"]["text"])
    assert payload == {"received": "contract-ok", "fixture_only": True}
    results.append({"case": "teammate_generic_contract_fixture", "status": "passed",
                    "note": "Test fixture only; no production quality algorithm added"})
    report = {"validation_mode": "scripted_llm_real_lagent_real_mcp", "live_deepseek_tested": False,
        "discovered_services": len(bridge.services), "discovered_tools": len(tools), "cases": results,
        "discovery_record_reused": str(args.catalog.resolve()) if args.catalog else None,
        "not_proven": ["LLM autonomous selection quality", "model scene accuracy", "benefit over fixed workflows"]}
    (run_dir / "validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("VALIDATION REPORT:", run_dir / "validation.json")


if __name__ == "__main__":
    main()
