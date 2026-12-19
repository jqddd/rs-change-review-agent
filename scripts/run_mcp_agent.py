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
    parser.add_argument("--m3-window", type=int, nargs=2, metavar=("X", "Y"),
                        help="Verify the 256x256 T1 window at these pixel offsets")
    parser.add_argument("--allow-m3-repair", action="store_true",
                        help="Permit one full-coverage translation of T2 followed by fresh geometry and quality checks")
    parser.add_argument("--analysis-manifest", type=Path)
    parser.add_argument("--bundle",type=Path,help="Named local input groups for --multi-task")
    parser.add_argument("--update-manifest", type=Path, help="New observations for --adaptive S-CCD")
    parser.add_argument("--state-path", type=Path, help="Prior monitor state for --adaptive updates")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/mcp-agent")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--max-calls", type=int, help="Tool budget (default 6 for chat, 14 for Scene C)")
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--review-uniform", action="store_true",
                        help="With --adaptive, compare a uniform T01/T03 mask against one eligible peer")
    parser.add_argument("--check-inputs", action="store_true",
                        help="With --adaptive, check grid, quality and alignment on RGB256 T01/T02/T03/T05")
    parser.add_argument("--tool-timeout", type=float, default=600)
    parser.add_argument("--startup-timeout", type=float, default=180)
    parser.add_argument("--require-tool", action="store_true", help="Fail verification if no successful real MCP call")
    workflow = parser.add_mutually_exclusive_group()
    workflow.add_argument("--multi-task",action="store_true",help="Plan independent results on one pair or a bundle")
    workflow.add_argument("--adaptive", action="store_true", help="Managed T01-T18 task planning and verified execution")
    workflow.add_argument("--review-building", action="store_true", help="Run the evidence-based building review workflow")
    workflow.add_argument("--review-scene", action="store_true", help="Run the managed Scene C RGB256 building workflow")
    workflow.add_argument("--review-goal", action="store_true", help="Use PNG/JPEG images and an explicit goal to propose a tool, verify its contract and execute")
    parser.add_argument("--dataset-id", default="", help="Declared dataset ID for the managed building workflow")
    parser.add_argument("--routing-evidence", type=Path, help="Experimental reference JSON for --review-building or --review-scene")
    parser.add_argument("--balanced-reference", action="store_true",
                        help="Experimental local RGB256 building selection, one detector, no dataset hint")
    parser.add_argument("--agent-reference", action="store_true",
                        help="DeepSeek chooses a native RGB256 detector using reference cards and anonymous features")
    parser.add_argument("--send-images", action="store_true",
                        help="Also send both original images to DeepSeek in --agent-reference mode")
    parser.add_argument("--confirm-alignment", action="store_true",
                        help="Managed workflows: caller confirms pixel alignment if automatic verification is inconclusive")
    parser.add_argument("--allow-trial", action="store_true", help="Allow a compatible provisional model without local accuracy evidence")
    args = parser.parse_args()
    if args.allow_m3_repair and args.m3_window is None:
        parser.error("--allow-m3-repair requires --m3-window X Y")
    if args.m3_window is not None:
        if not (args.review_scene or (args.adaptive and args.check_inputs)):
            parser.error("--m3-window needs --review-scene or --adaptive --check-inputs")
        if min(args.m3_window) < 0 or args.confirm_alignment:
            parser.error("Use nonnegative M3 offsets without --confirm-alignment")
    if args.bundle and not args.multi_task:
        parser.error("--bundle requires --multi-task")
    if args.multi_task:
        from agent_framework.multi_task import load_sources,run_multi
        if not (args.question or '').strip() or args.analysis_manifest or args.dataset_id:
            parser.error("--multi-task requires --question and either a direct image pair or --bundle")
        if args.bundle:
            if args.image_before or args.image_after or args.confirm_alignment:
                parser.error("Set image paths and alignment per group inside --bundle")
            try:
                sources=load_sources(args.bundle)
            except (OSError,ValueError) as exc:
                parser.error(str(exc))
        elif args.image_before and args.image_after:
            sources={'A':dict(before=args.image_before,after=args.image_after,confirm_alignment=args.confirm_alignment)}
        else:
            parser.error("Missing --bundle or image pair for --multi-task")
    if args.review_uniform and not args.adaptive:
        parser.error("--review-uniform requires --adaptive")
    if args.check_inputs and (not args.adaptive or args.analysis_manifest or args.update_manifest or args.state_path
                              or not args.image_before or not args.image_after):
        parser.error("--check-inputs requires --adaptive and a direct pair without manifests or state")
    if args.adaptive and not (args.question or '').strip():
        parser.error("--adaptive requires --question")
    if not args.adaptive and (args.update_manifest or args.state_path):
        parser.error("--update-manifest and --state-path require --adaptive")
    if (args.review_building or args.review_scene or args.review_goal) and (args.image_before is None or args.image_after is None):
        parser.error("Managed review requires --image-before and --image-after")
    if args.review_goal and not args.question:
        parser.error("--review-goal requires --question with an explicit analysis goal")
    if args.review_goal and args.analysis_manifest:
        parser.error("--review-goal currently accepts direct PNG/JPEG pairs; use the normal Agent for manifest inputs")
    if args.review_goal and args.max_calls is not None and args.max_calls<3:
        parser.error("--review-goal requires a budget of at least3 calls for profiling, precheck and detection")
    if args.max_calls is not None and args.max_calls < 1:
        parser.error("--max-calls must be positive")
    if args.routing_evidence and not (args.review_building or args.review_scene):
        parser.error("--routing-evidence requires --review-building or --review-scene")
    if args.send_images and not args.agent_reference:
        parser.error("--send-images requires --agent-reference")
    if args.agent_reference and args.balanced_reference:
        parser.error("Choose one of --agent-reference and --balanced-reference")
    if args.balanced_reference or args.agent_reference:
        if not args.review_building or args.dataset_id or args.allow_trial or args.routing_evidence or args.analysis_manifest:
            parser.error("Reference selection requires --review-building and direct images without dataset or routing overrides")
        if args.max_calls is not None and args.max_calls<4:
            parser.error("Reference selection requires a budget of four MCP calls")
    max_calls = args.max_calls or (12 if args.multi_task else 14 if args.review_scene else 10 if args.check_inputs else 8 if args.review_building else 6)
    run_dir = args.output_dir.resolve() / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
    default_services = "all"
    if args.review_building:
        default_services = "domain_review,tinycd,tinycd_whu,changer_s2looking,snunet,bit,changeformer_levir,ddpm_cd,mci_road"
    if args.balanced_reference or args.agent_reference:
        default_services = "domain_review,tinycd,tinycd_whu"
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
    if args.multi_task:
        result=run_multi(bridge,DeepSeekChat(get_deepseek_key(),model=args.model),args.question,
                         sources,max_calls=max_calls)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        print("记录",run_dir/'multi_result.json')
        return 0 if result['status']=='completed' else 2
    if args.adaptive:
        from agent_framework.adaptive import run_adaptive
        from agent_framework.uniform_review import run_reviewed
        if args.check_inputs:
            from agent_framework.input_review import run_checked
            runner=run_checked
            extra=dict(review_uniform=args.review_uniform, m3_window=args.m3_window,
                       allow_m3_repair=args.allow_m3_repair)
        else:
            runner = run_reviewed if args.review_uniform else run_adaptive
            extra=dict(manifest=args.analysis_manifest,update=args.update_manifest,state=args.state_path)
        report = runner(bridge,DeepSeekChat(get_deepseek_key(),model=args.model),args.question,
                              before=args.image_before,after=args.image_after,**extra,max_calls=max_calls,
                              confirm_alignment=args.confirm_alignment,dataset_id=args.dataset_id)
        print(json.dumps({k:report.get(k) for k in ('status','reason','calls','intent','decisions','deliveries','review','input_review')},
                         ensure_ascii=False,indent=2))
        print("记录",run_dir/'adaptive_result.json')
        return 0 if report['status']=='completed' else 2
    if args.review_goal:
        from agent_framework.goal_review import run_goal_review
        review = run_goal_review(bridge,DeepSeekChat(get_deepseek_key(),model=args.model),args.question,
                                 args.image_before,args.image_after,confirm_alignment=args.confirm_alignment)
        record = run_dir/'goal_review.json'
        record.write_text(json.dumps(review,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({'status':review['status'],'reason':review['reason'],'record':str(record)},ensure_ascii=False))
        return 0 if review['status']=='completed' else 2
    if args.review_scene:
        from agent_framework.scene_review import run_scene_review
        review = run_scene_review(bridge, args.image_before, args.image_after, args.dataset_id,
                                  max_calls=max_calls, confirm_alignment=args.confirm_alignment,
                                  m3_window=args.m3_window, allow_m3_repair=args.allow_m3_repair,
                                  routing_evidence_path=args.routing_evidence or "")
        record = run_dir / "scene_review.json"
        record.write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"复核状态 {review['status']}｜模型 {review['selected_tool']}｜原因 {review['reason']}｜记录 {record}")
        return 0 if review["status"] == "candidate_ready" else 2
    if args.review_building:
        from agent_framework.building_review import run_building_review
        review = run_building_review(bridge, args.image_before, args.image_after, args.dataset_id, args.allow_trial,
                                     routing_evidence_path=args.routing_evidence or "",
                                     balanced_reference=args.balanced_reference,confirm_alignment=args.confirm_alignment,
                                     choice_llm=DeepSeekChat(get_deepseek_key(),model=args.model) if args.agent_reference else None,
                                     send_images=args.send_images,max_calls=max_calls)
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
