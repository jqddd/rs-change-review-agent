"""Run the original Lagent ReAct framework against the isolated MCP library."""
from __future__ import annotations

import argparse
from datetime import datetime
from getpass import getpass
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_framework.building_backends import BACKENDS

QUICKSTART_WEIGHT_SHA256 = "743645b87199c96bd0c3271ae5df6f0918b3f1d84618dfb9396843ca08ee4a3e"


def fail(message, next_step):
    print(f"启动或交付未完成。{message}\n下一步：{next_step}", file=sys.stderr, flush=True)
    return 1


def validate_services(services):
    for name, spec in services.items():
        env = spec.get("env", {})
        if not isinstance(env, dict) or not all(isinstance(value, str) for value in env.values()):
            raise ValueError(f"{name} 的 env 必须是字符串映射。")
        if spec.get("result_contract", "generic") not in ("generic", "rs_inference"):
            raise ValueError(f"{name} 的 result_contract 应为 generic 或 rs_inference。")
        if "command" in spec:
            command, args, cwd = spec["command"], spec.get("args", []), spec.get("cwd", str(ROOT))
            if (not isinstance(command, str) or not command.strip() or not isinstance(args, list)
                    or not all(isinstance(arg, str) for arg in args)
                    or not isinstance(cwd, str) or not cwd.strip()):
                raise ValueError(f"{name} 的 command、args 或 cwd 格式有误。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question")
    parser.add_argument("--offline-fixed", action="store_true",
                        help="Run the fixed registered single-tile review once using local MCP, without an LLM or API key")
    parser.add_argument("--offline-auto", action="store_true",
                        help="Inspect every requested target, verify geometry, and finish with a result or diagnostic")
    parser.add_argument("--target", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"),
                        help="One 256x256 target in T1 pixel coordinates with --offline-auto (default: whole image)")
    parser.add_argument("--services", default="all", help="all or comma-separated configured service names")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/agent/services.json")
    parser.add_argument("--extra-config", type=Path, action="append", default=[], help="Additional teammate MCP configs; repeatable")
    parser.add_argument("--list-tools", action="store_true", help="Real MCP discovery; no LLM or API key")
    parser.add_argument("--image-before", type=Path)
    parser.add_argument("--image-after", type=Path)
    parser.add_argument("--analysis-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/mcp-agent")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--model")
    parser.add_argument("--max-calls", type=int, help="MCP call budget; default 16 for the dialogue workflow")
    parser.add_argument("--max-turns", type=int, default=18)
    parser.add_argument("--tool-timeout", type=float, default=600)
    parser.add_argument("--startup-timeout", type=float, default=180)
    parser.add_argument("--require-tool", action="store_true", help="Fail verification if no successful real MCP call")
    parser.add_argument("--require-report", action="store_true", help="Require successful module 7 Markdown and JSON artifacts in this run")
    parser.add_argument("--require-building-review", action="store_true", help="Require the single-tile reviewed-building contract for this task")
    parser.add_argument("--building-backend", choices=tuple(BACKENDS), help="Fixed detector for the reviewed building workflow")
    parser.add_argument("--workflow-mode", default="fixed", metavar="MODE",
                        help="Fixed building workflow (default), bounded verification, or historical routing")
    args = parser.parse_args()
    if args.target and not args.offline_auto:
        return fail("--target 需要 --offline-auto。", "指定自动目标窗入口。")
    if args.offline_auto and (args.offline_fixed or args.question is not None or args.list_tools
                              or args.model or args.building_backend or args.analysis_manifest or args.workflow_mode != "fixed"):
        return fail("自动目标窗入口的参数冲突。", "提供双期原图和本地服务配置，选用 --offline-auto。")
    if not args.offline_auto and args.max_calls is None:
        args.max_calls = 16
    if args.offline_fixed and (args.question is not None or args.workflow_mode != "fixed" or args.list_tools
                               or args.model is not None or args.building_backend or args.analysis_manifest):
        return fail("--offline-fixed 与本次参数不兼容。",
                    "只用 fixed，提供双期路径，并省略 --question、--list-tools、--model、--building-backend 和 --analysis-manifest。")
    if args.question is not None and not args.question.strip():
        return fail("任务文字为空。", "提供非空的 --question，或在交互式终端省略此参数。")
    if ((args.max_calls is not None and not 1 <= args.max_calls <= (10000 if args.offline_auto else 20))
            or not 2 <= args.max_turns <= 30):
        return fail("调用和轮数预算超出范围。", "将 --max-calls 设为 1–20，--max-turns 设为 2–30。")
    if not all(0 < value < float("inf") for value in (args.tool_timeout, args.startup_timeout)):
        return fail("工具或启动超时参数无效。", "为两个超时参数提供有限的正秒数。")
    input_paths = {key: value for key, value in {
        "image_before": args.image_before, "image_after": args.image_after,
        "analysis_manifest": args.analysis_manifest}.items() if value is not None}
    if not args.list_tools:
        if (args.offline_auto or args.offline_fixed or args.require_building_review or args.building_backend
                or args.image_before or args.image_after) and not (args.image_before and args.image_after):
            return fail("双期影像路径不全。", "按时间顺序同时提供 --image-before 和 --image-after，然后重新执行。")
        for name, path in input_paths.items():
            if not path.is_file():
                return fail(f"{name} 文件不存在或不可读取：{path}。", "检查实际文件路径和访问权限，然后用新路径重新执行。")
    try:
        from agent_framework.mcp_bridge import MCPBridge, merge_services
        if args.offline_auto:
            from agent_framework.offline_auto import run
        else:
            from agent_framework.lagent_agent import DeepSeekChat, run_agent
        from agent_framework.building_review import WORKFLOW_MODES
    except (ImportError, OSError) as exc:
        return fail(f"Agent Python 环境不可用：{exc}。", "按 README.md 的场景 C 运行环境说明同步 agent_runtime/uv.lock，用通过 Pillow、Rasterio、NumPy 和 MCP 导入检查的解释器重试。")
    if args.workflow_mode not in (*WORKFLOW_MODES, "legacy"):
        return fail(f"未知工作流 {args.workflow_mode}。", "新任务使用默认 fixed；可用模式为 " + "、".join((*WORKFLOW_MODES, "legacy")) + "。")
    run_dir = args.output_dir.resolve() / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
    try:
        services = merge_services([args.config, *args.extra_config], args.services)
        validate_services(services)
    except (OSError, ValueError, TypeError) as exc:
        return fail(str(exc), "检查 --config / --extra-config 的本机 JSON、--services 名单及输出目录写入权限。")
    quickstart = args.config.resolve() == ROOT / "configs/agent/scene-c-quickstart.json"
    if quickstart and "scene_tinycd" in services:
        weight = ROOT / "algorithms/tinycd/pretrained_models/levir_best.pth"
        try:
            with weight.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != QUICKSTART_WEIGHT_SHA256:
                    raise ValueError("TinyCD 样例权重 SHA-256 不一致。")
        except (OSError, ValueError) as exc:
            return fail(f"样例权重不可用：{exc}", f"按 Windows 快速开始从同版资产恢复 {weight}，再执行 --list-tools。")
    key = "" if args.list_tools or args.offline_fixed or args.offline_auto else os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not args.list_tools and not args.offline_fixed and not args.offline_auto and not key and (args.question is not None or not sys.stdin.isatty()):
        return fail("当前命令缺少 DeepSeek 凭据。",
                    "已登记单窗可移除 --question 并使用 --offline-fixed。在线任务请配置 DEEPSEEK_API_KEY，仅发现工具使用 --list-tools。")
    try:
        bridge = MCPBridge(services, run_dir, device=args.device,
                           startup_timeout=args.startup_timeout, tool_timeout=args.tool_timeout)
    except OSError as exc:
        return fail(f"无法建立运行目录：{exc}", "提供可写的 --output-dir 后重试。")
    print(f"运行记录：{run_dir}", flush=True)
    print(f"正在发现 {len(services)} 个 MCP 服务（只读元数据，不加载模型）……", flush=True)
    try:
        bridge.discover()
    except OSError as exc:
        return fail(f"服务发现记录无法写入：{exc}", f"提供可写的 --output-dir，检查 {run_dir} 后重跑 --list-tools。")
    print(f"发现 {len(bridge.tools)} 个工具；不可连接服务 {len(bridge.discovery_errors)} 个。", flush=True)
    for name in bridge.tools:
        print("  " + name)
    if bridge.discovery_errors:
        print(json.dumps(bridge.discovery_errors, ensure_ascii=False, indent=2))
        if not args.offline_auto and (args.list_tools or quickstart or args.services != "all" or not bridge.tools):
            return fail("所选服务发现失败。", f"查看 {run_dir / 'catalog.json'} 和相应服务的 stderr 日志，检查解释器、依赖及入口，再运行 --list-tools。")
    if args.list_tools:
        return 0
    if args.offline_auto:
        try:
            receipt = run(bridge, args.image_before, args.image_after, args.target, args.max_calls)
        except (ImportError, OSError) as exc:
            return fail(f"自动入口未能启动或写出结果：{exc}。", "核对 README.md 的场景 C 运行环境、--output-dir 写入权限和剩余空间。")
        print(f"自动处理结束：{receipt['outcome']}。{receipt['reason']}\n结果：{run_dir / 'report.md'}", flush=True)
        return 0 if receipt["outcome"] in {"delivered", "partially_delivered"} else 1
    if not bridge.tools:
        return fail("未发现可用 MCP 工具。", f"检查 {run_dir / 'catalog.json'} 及本机服务配置，再运行 --list-tools。")
    required_tools = set()
    require_report = args.require_report or args.offline_fixed
    require_building_review = args.require_building_review or args.offline_fixed
    if require_report:
        required_tools.add("stats_report")
    if require_building_review:
        required_tools.update(("grid_inspect", "quality_inspect"))
        if require_report:
            required_tools.add("review_candidates")
    missing = required_tools.difference(bridge.tools)
    if missing:
        return fail("缺少请求所需的 MCP 工具：" + "、".join(sorted(missing)) + "。",
                    "启用相应场景 C 服务，并用同一配置运行 --list-tools 核对。")
    context = {"input_paths_on_server": {key: str(value.resolve()) for key, value in input_paths.items()},
        "fixed_output_directory": str(run_dir / "artifacts"),
        "unavailable_services": bridge.discovery_errors}
    if not args.offline_fixed and not key:
        try:
            key = getpass("请输入 DeepSeek API Key（输入不显示）：").strip()
        except (EOFError, KeyboardInterrupt):
            return fail("凭据读取中断。", "用交互式 PowerShell 重新启动，或先配置 DEEPSEEK_API_KEY。")
        if not key:
            return fail("DeepSeek 凭据为空。", "配置有效凭据，或使用 --list-tools 检查本地服务。")
    llm = None if args.offline_fixed else DeepSeekChat(key, model="deepseek-flash" if args.model is None else args.model)
    if args.offline_fixed:
        print("任务来源：--offline-fixed。检查已登记单窗并保留原始预测掩膜。", flush=True)
    history = []
    while True:
        try:
            question = None if args.offline_fixed else args.question or input("\n你（exit退出）：").strip()
        except (EOFError, KeyboardInterrupt):
            return fail("未读取到任务指令。", "用 --question 传入单次任务，或在交互式终端重新启动。")
        if not args.offline_fixed and (not question or question.lower() == "exit"):
            return 0
        try:
            result = run_agent(question, llm, bridge, context=json.dumps(context, ensure_ascii=False),
                max_calls=args.max_calls, max_turns=args.max_turns,
                history=history, require_tool=args.require_tool or args.offline_fixed, require_report=require_report,
                require_building_review=require_building_review, building_backend=args.building_backend,
                workflow_mode=args.workflow_mode, offline_fixed=args.offline_fixed)
        except OSError as exc:
            return fail(f"无法保存本轮运行证据：{exc}。", f"检查 {run_dir} 的权限及可用空间后重跑。")
        summary = "\nChange-Agent：" + result["response"]
        review = result.get("review") or {}
        outcome = review.get("outcome")
        evidence = review.get("evidence") or {}
        customer_first = args.offline_fixed and result["status"] == "completed" and outcome == "delivered"
        if not customer_first:
            print(summary)
        if result["status"] == "completed" and outcome in {"delivered", "partially_delivered"}:
            from agent_framework.review_handoff import export_customer_delivery

            try:
                destination = Path(result["run_record"]).parent / "customer-delivery"
                delivery = export_customer_delivery(evidence["handoff"], destination)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                return fail(f"客户交付目录未生成：{exc}。", f"核查 {run_dir} 的交付清单、剩余空间和写入权限后重跑。")
            print(f"客户交付目录：{delivery}。请复制整个目录，打开其中的 report.md。", flush=True)
            if customer_first:
                print(summary)
        if (outcome == "needs_review" and evidence.get("manual_handoff") and not evidence.get("initial_mask")
                and ((evidence.get("quality_assessment") or {}).get("repair") or {}).get("derived")):
            from agent_framework.review_handoff import export_customer_review

            try:
                destination = Path(result["run_record"]).parent / "customer-review"
                if review_folder := export_customer_review(evidence["manual_handoff"], destination):
                    print(f"客户复核目录：{review_folder}。打开其中的 manual-handoff.md。", flush=True)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                print(f"客户复核目录未生成：{exc}。下一步请检查本机交接清单和目录权限。", file=sys.stderr)
        business = f"；业务状态：{outcome}" if outcome else ""
        print(f"执行状态：{result['status']}{business}；真实成功调用：{result['successful_tool_calls']}；记录：{run_dir}")
        if result.get("error"):
            print(result["error"])
        failed_call = next((call for call in reversed(result.get("invocations", [])) if not call["ok"]), None)
        if failed_call and (result["status"] != "completed" or outcome == "needs_review"):
            name = bridge.tools.get(failed_call["tool"], {}).get("server")
            if name:
                log = run_dir / (name + ".stderr.log")
                error = str(failed_call.get("error", "")).casefold()
                if "timed out" in error or "timeouterror" in error:
                    print(f"下一步：查看 {log} 并确认服务可正常完成该检测。若处理确需更久，按部署限额调整 --tool-timeout 后重新运行。")
                else:
                    print(f"下一步：先查看 {log}。核对该服务的输入、环境和模型文件后重跑。")
        elif outcome == "needs_review" and "双期顺序相反" in (evidence.get("stop_reason") or ""):
            print("下一步：按部署登记把 T1 传给 --image-before、T2 传给 --image-after，再用新运行重跑。")
        elif result.get("error") and "DeepSeek" in result["error"]:
            print("下一步：核对本机 DeepSeek 凭据、模型和连接后重跑。")
        elif result.get("error") and "缺少工具" in result["error"]:
            print("下一步：启用错误中列出的工具服务，用同一配置运行 --list-tools 后重跑。")
        history = result.get("history", history)
        if args.offline_fixed:
            return 0 if result["status"] == "completed" and outcome == "delivered" else 1
        if args.question:
            return 0 if result["status"] == "completed" and outcome not in {"needs_review", "routing_error"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
