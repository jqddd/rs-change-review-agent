"""Run the original Lagent ReAct framework against the isolated MCP library."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_framework.mcp_bridge import MCPBridge, merge_services
from agent_framework.lagent_agent import DeepSeekChat, run_agent
from agent_framework.credentials import get_deepseek_key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question")
    parser.add_argument("--services", help="all or comma-separated configured service names")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/agent/services.json")
    parser.add_argument("--extra-config", type=Path, action="append", default=[], help="Additional teammate MCP configs; repeatable")
    parser.add_argument("--list-tools", action="store_true", help="Real MCP discovery; no LLM or API key")
    parser.add_argument("--image-before", type=Path)
    parser.add_argument("--image-after", type=Path)
    parser.add_argument("--analysis-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/mcp-agent")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--max-calls", type=int, help="Tool budget (default 6 for chat, 14 for Scene C)")
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--tool-timeout", type=float, default=600)
    parser.add_argument("--startup-timeout", type=float, default=180)
    parser.add_argument("--require-tool", action="store_true", help="Fail verification if no successful real MCP call")
    workflow = parser.add_mutually_exclusive_group()
    workflow.add_argument("--review-building", action="store_true", help="Run the evidence-based building review workflow")
    workflow.add_argument("--review-scene", action="store_true", help="Run the managed Scene C RGB256 building workflow")
    parser.add_argument("--dataset-id", default="", help="Declared dataset ID for the managed building workflow")
    parser.add_argument("--routing-evidence", type=Path, help="Explicit experimental reference JSON for --review-building")
    parser.add_argument("--confirm-alignment", action="store_true",
                        help="Scene C only: caller confirms pixel alignment if automatic verification is inconclusive")
    parser.add_argument("--allow-trial", action="store_true", help="Allow a compatible provisional model without local accuracy evidence")
    args = parser.parse_args()
    if (args.review_building or args.review_scene) and (args.image_before is None or args.image_after is None):
        parser.error("Managed review requires --image-before and --image-after")
    if args.max_calls is not None and args.max_calls < 1:
        parser.error("--max-calls must be positive")
    if args.routing_evidence and not args.review_building:
        parser.error("--routing-evidence requires --review-building")
    max_calls = args.max_calls or (14 if args.review_scene else 6)
    run_dir = args.output_dir.resolve() / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
    default_services = "all"
    if args.review_building:
        default_services = "domain_review,tinycd,tinycd_whu,changer_s2looking,snunet,bit,changeformer_levir,ddpm_cd,mci_road"
    if args.review_scene:
        default_services = "scene_review,domain_review,tinycd,tinycd_whu"
    selection = args.services or default_services
    services = merge_services([args.config, *args.extra_config], selection)
    bridge = MCPBridge(services, run_dir, device=args.device,
                       startup_timeout=args.startup_timeout, tool_timeout=args.tool_timeout)
    print(f"运行记录：{run_dir}", flush=True)
    print(f"正在发现 {len(services)} 个 MCP 服务（只读元数据，不加载模型）……", flush=True)
    bridge.discover()
    print(f"发现 {len(bridge.tools)} 个工具；不可连接服务 {len(bridge.discovery_errors)} 个。", flush=True)
    for name in bridge.tools:
        print("  " + name)
    if bridge.discovery_errors:
        print(json.dumps(bridge.discovery_errors, ensure_ascii=False, indent=2))
    if args.list_tools:
        return 1 if bridge.discovery_errors else 0
    if not bridge.tools:
        return 1
    if args.review_scene:
        from agent_framework.scene_review import run_scene_review
        review = run_scene_review(bridge, args.image_before, args.image_after, args.dataset_id,
                                  max_calls=max_calls, confirm_alignment=args.confirm_alignment)
        record = run_dir / "scene_review.json"
        record.write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"复核状态 {review['status']}｜模型 {review['selected_tool']}｜原因 {review['reason']}｜记录 {record}")
        return 0 if review["status"] == "candidate_ready" else 2
    if args.review_building:
        from agent_framework.building_review import run_building_review
        review = run_building_review(bridge, args.image_before, args.image_after, args.dataset_id, args.allow_trial,
                                     routing_evidence_path=args.routing_evidence or "")
        record = run_dir / "building_review.json"
        record.write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"复核状态 {review['status']}｜模型 {review['selected_tool']}｜记录 {record}")
        return 0 if review["status"] == "candidate_ready" else 2
    context = {"input_paths_on_server": {key: str(value.resolve()) for key, value in {
        "image_before": args.image_before, "image_after": args.image_after,
        "analysis_manifest": args.analysis_manifest}.items() if value is not None},
        "fixed_output_directory": str(run_dir / "artifacts"),
        "unavailable_services": bridge.discovery_errors}
    key = get_deepseek_key()
    llm = DeepSeekChat(key, model=args.model)
    history = []
    while True:
        question = args.question or input("\n你（exit退出）：").strip()
        if not question or question.lower() == "exit":
            return 0
        result = run_agent(question, llm, bridge, context=json.dumps(context, ensure_ascii=False),
            max_calls=max_calls, max_turns=args.max_turns,
            history=history, require_tool=args.require_tool)
        print("\nChange-Agent：" + result["response"])
        print(f"状态：{result['status']}；真实成功调用：{result['successful_tool_calls']}；记录：{run_dir}")
        if result.get("error"):
            print(result["error"])
        history = result.get("history", history)
        if args.question:
            return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
