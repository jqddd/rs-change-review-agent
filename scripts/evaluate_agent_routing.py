"""Real DeepSeek routing checks with RGB and manifest-based task suites.

Every case sees the same tool catalog. Expected tool labels remain evaluator-only.
Passing selected fixtures does not establish model accuracy or broad reliability.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import json
from pathlib import Path
import struct
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_framework.mcp_bridge import MCPBridge, load_services
from agent_framework.lagent_agent import DeepSeekChat, run_agent
from agent_framework.routing_evaluation import cases, expanded_cases, assess, BASIC_SERVICES, EXPANDED_SERVICES
from agent_framework.credentials import get_deepseek_key
from agent_framework.multimodal_evaluation import manifest_cases, manifest_overviews
from agent_framework.evaluation_checkpoint import verified_checkpoint


def require_rgb_png(path, size=(256, 256)):
    with path.open("rb") as stream:
        header = stream.read(29)
    if (len(header) != 29 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR"
            or struct.unpack(">II", header[16:24]) != tuple(size) or header[24:26] != bytes([8, 2])):
        raise ValueError(f"Routing fixture must be actual {size} RGB8 PNG: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-before", type=Path, default=ROOT / "Multi_change/demo_images/A.png")
    parser.add_argument("--image-after", type=Path, default=ROOT / "Multi_change/demo_images/B.png")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--suite", choices=("basic", "expanded", "multimodal", "full"), default="basic")
    parser.add_argument("--case", action="append", help="Run only named cases from the suite; repeatable")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--network-retries", type=int, choices=(0, 1), default=0)
    parser.add_argument("--resume", type=Path, help="Reuse passing records and the catalog from a prior run of this suite; failures rerun")
    parser.add_argument("--list-cases", action="store_true", help="No network, no Key, no inference")
    args = parser.parse_args()
    if not 1 <= args.repeat <= 10:
        parser.error("--repeat must be 1..10")
    if args.suite == "basic":
        tests = cases(args.image_before, args.image_after)
    elif args.suite == "expanded":
        tests = expanded_cases(ROOT, args.image_before, args.image_after)
    else:
        tests = manifest_cases(ROOT, args.image_before, args.image_after)
        if args.suite == "full":
            tests = expanded_cases(ROOT, args.image_before, args.image_after) + tests
    if args.case:
        unknown = set(args.case) - {case["id"] for case in tests}
        if unknown:
            parser.error(f"Unknown cases: {sorted(unknown)}")
        tests = [case for case in tests if case["id"] in args.case]
    if args.list_cases:
        print(json.dumps(tests, ensure_ascii=False, indent=2))
        return 0
    for case in tests:
        inputs = case["inputs"]
        manifest_overviews(inputs)  # Parse/check referenced manifest JSONs before any API request.
        for field, role in (("image_before", "before"), ("image_after", "after")):
            if field in inputs:
                size = inputs.get("input_size", inputs.get("input_sizes", {}).get(role))
                require_rgb_png(Path(inputs[field]), size)
    directory = ROOT / "outputs/mcp-agent-routing" / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
    selection = BASIC_SERVICES if args.suite == "basic" else EXPANDED_SERVICES if args.suite == "expanded" else "all"
    services = load_services(ROOT / "configs/agent/services.json", selection)
    discovery = MCPBridge(services, directory / "discovery", device=args.device)
    print("测试目录：", directory, flush=True)
    previous = {}
    if args.resume:
        saved = json.loads((args.resume / "summary.json").read_text(encoding="utf-8"))
        if saved.get("suite") != args.suite or saved.get("model") != args.model or set(saved.get("services", [])) != set(services):
            raise ValueError("Resume requires the same suite, model and service catalog")
        catalog = json.loads((args.resume / "discovery/catalog.json").read_text(encoding="utf-8"))
        if catalog["discovery_errors"]:
            raise ValueError("Cannot resume an incomplete discovery")
        discovery.tools = catalog["tools"]
        (discovery.run_dir / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
        previous = {(item["iteration"], item["case"]): item for item in saved["cases"]}
        print("恢复已发现的工具目录；仅跳过校验通过的已有记录。", flush=True)
    else:
        discovery.discover()
    expected_count = len(services) if args.suite in ("basic", "expanded") else 20
    if discovery.discovery_errors or len(discovery.tools) != expected_count:
        raise RuntimeError("All suite tools must be available; inspect discovery/catalog.json")
    needed = {name for case in tests if case["expected_tool"] for name in case.get("expected_tools", [case["expected_tool"]])}
    if not needed.issubset(discovery.tools):
        raise RuntimeError(f"Suite tool names missing from catalog: {sorted(needed - discovery.tools.keys())}")
    key = get_deepseek_key()
    llm = DeepSeekChat(key, model=args.model, network_retries=args.network_retries)
    summary = {"mode": "live_deepseek_real_mcp", "model": args.model,
               "repeat": args.repeat, "suite": args.suite, "services": list(services), "cases": [],
               "resumed_from": str(args.resume.resolve()) if args.resume else None,
               "scope": "Task routing/state handoff only; alignment assumed, most non-RGB fixtures synthetic; no accuracy or model-optimality claim",
               "manual_review": "Inspect every answer and refusal reason before accepting the result"}
    for iteration in range(args.repeat):
        for case in tests:
            bridge = MCPBridge(services, directory / f"{iteration + 1}-{case['id']}", device=args.device)
            bridge.tools = discovery.tools
            print(f"\n测试 {iteration + 1}/{args.repeat}：{case['id']}", flush=True)
            # Fresh history for every test, particularly the missing-after case.
            # Neither expected_tool nor prior case paths/results enter this prompt.
            context = json.dumps({"provided_inputs": case["inputs"],
                                  "fixed_output_directory": str(bridge.run_dir / "artifacts"),
                                  "manifest_overviews": manifest_overviews(case["inputs"])}, ensure_ascii=False)
            started = time.monotonic()
            old = previous.get((iteration + 1, case["id"]))
            result = verified_checkpoint(case, old["record"]) if old else None
            reused = result is not None
            if not reused:
                result = run_agent(case["question"], llm, bridge, context=context,
                                   max_calls=4, max_turns=8, require_tool=False)
            score = assess(case, result)
            score.update(iteration=iteration + 1, elapsed_seconds=time.monotonic() - started,
                         reused_checkpoint=reused,
                         record=old["record"] if reused else str(bridge.run_dir / "agent_result.json"))
            summary["cases"].append(score)
            summary["execution_passed"] = sum(item["execution_passed"] for item in summary["cases"])
            summary["strict_passed"] = sum(item["strict_passed"] for item in summary["cases"])
            summary["transport_retries"] = llm.transport_retry_count
            (directory / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            print("复用先前真实运行记录（产物哈希已复核）。" if reused else result["response"])
            print(json.dumps(score, ensure_ascii=False))
            if result.get("status") == "failed":
                print("运行失败，停止后续 API 请求。详情：", result.get("error"))
                return 1
    print(f"\n执行检查通过 {summary['execution_passed']}/{len(summary['cases'])}；"
          f"严格通过 {summary['strict_passed']}/{len(summary['cases'])}。")
    print("仍需人工检查回答；汇总：", directory / "summary.json")
    return 0 if summary["strict_passed"] == len(summary["cases"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
