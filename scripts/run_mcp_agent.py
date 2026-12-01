"""Run the original Lagent ReAct framework against the isolated MCP library."""
from __future__ import annotations

import argparse
from datetime import datetime
from getpass import getpass
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_framework.mcp_bridge import MCPBridge, merge_services
from agent_framework.lagent_agent import DeepSeekChat, run_agent
from agent_framework.building_backends import BACKENDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question")
    parser.add_argument("--services", default="all", help="all or comma-separated configured service names")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/agent/services.json")
    parser.add_argument("--extra-config", type=Path, action="append", default=[], help="Additional teammate MCP configs; repeatable")
    parser.add_argument("--list-tools", action="store_true", help="Real MCP discovery; no LLM or API key")
    parser.add_argument("--image-before", type=Path)
    parser.add_argument("--image-after", type=Path)
    parser.add_argument("--analysis-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/mcp-agent")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--max-calls", type=int, default=16)
    parser.add_argument("--max-turns", type=int, default=18)
    parser.add_argument("--tool-timeout", type=float, default=600)
    parser.add_argument("--startup-timeout", type=float, default=180)
    parser.add_argument("--require-tool", action="store_true", help="Fail verification if no successful real MCP call")
    parser.add_argument("--require-report", action="store_true", help="Require successful module 7 Markdown and JSON artifacts in this run")
    parser.add_argument("--require-building-review", action="store_true", help="Require the single-tile reviewed-building contract for this task")
    parser.add_argument("--building-backend", choices=tuple(BACKENDS), help="Fixed detector for the reviewed building workflow")
    args = parser.parse_args()
    run_dir = args.output_dir.resolve() / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
    services = merge_services([args.config, *args.extra_config], args.services)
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
    if args.require_report and "stats_report" not in bridge.tools:
        parser.error("--require-report needs the change_statistics service")
    context = {"input_paths_on_server": {key: str(value.resolve()) for key, value in {
        "image_before": args.image_before, "image_after": args.image_after,
        "analysis_manifest": args.analysis_manifest}.items() if value is not None},
        "fixed_output_directory": str(run_dir / "artifacts"),
        "unavailable_services": bridge.discovery_errors}
    key = os.environ.get("DEEPSEEK_API_KEY") or getpass("请输入 DeepSeek API Key（输入不显示）：")
    llm = DeepSeekChat(key, model=args.model)
    history = []
    while True:
        question = args.question or input("\n你（exit退出）：").strip()
        if not question or question.lower() == "exit":
            return 0
        result = run_agent(question, llm, bridge, context=json.dumps(context, ensure_ascii=False),
            max_calls=args.max_calls, max_turns=args.max_turns,
            history=history, require_tool=args.require_tool, require_report=args.require_report,
            require_building_review=args.require_building_review, building_backend=args.building_backend)
        print("\nChange-Agent：" + result["response"])
        print(f"状态：{result['status']}；真实成功调用：{result['successful_tool_calls']}；记录：{run_dir}")
        if result.get("error"):
            print(result["error"])
        history = result.get("history", history)
        if args.question:
            return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
