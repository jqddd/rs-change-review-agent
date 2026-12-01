"""Live, single-detector acceptance test for the Scene C module handoffs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from uuid import uuid4

from validate_scene_agent import A, B, ROOT, SCENE
from agent_framework.lagent_agent import DeepSeekChat, run_agent
from agent_framework.mcp_bridge import MCPBridge, load_services


GRID, QUALITY, ALIGN = "grid_inspect", "quality_inspect", "alignment_inspect_with_local_motion"
FIX, REGISTER = "repair_match", "alignment_register"
DETECT, REVIEW, REPORT = "detect_building_change", "review_candidates", "stats_report"
FLOW = [GRID, QUALITY, ALIGN, DETECT, REVIEW, REPORT]
# The expected edges are consumed only by the evaluator after the model finishes.
CASES = {
    "clean": ("same", FLOW, REPORT),
    "quality_recovered": ("dark", [GRID, QUALITY, FIX, QUALITY, DETECT, REVIEW, REPORT], REPORT),
    "repair_unavailable": ("dark", [GRID, QUALITY, FIX], FIX),
    "repair_ineffective": ("dark", [GRID, QUALITY, FIX, QUALITY], QUALITY),
    "quality_and_offset": ("dark_shift", [GRID, QUALITY, FIX, QUALITY, ALIGN, REGISTER], REGISTER),
    "input_missing": ("missing", [GRID], GRID),
    "grid_incompatible": ("small", [GRID], GRID),
    "alignment_unknown": ("B", [GRID, ALIGN], ALIGN),
    "alignment_refused": ("large_shift", [GRID, ALIGN], ALIGN),
    "partial_after_registration": ("shift", [GRID, ALIGN, REGISTER], REGISTER),
    "mask_keep": ("B", FLOW, REPORT),
    "mask_update": ("B", [*FLOW[:-1], REVIEW, REPORT], REPORT),
    "mask_insufficient_evidence": ("B", [*FLOW[:-1], "review_flip_evidence", REVIEW], REVIEW),
    "mask_unreadable": ("B", FLOW[:-1], REVIEW),
    "detector_unavailable": ("B", FLOW[:-2], DETECT),
    "report_unavailable": ("B", FLOW, REPORT),
    "budget": ("B", [GRID], GRID),
    "review_budget": ("B", FLOW[:-1], REVIEW),
}

POLICY = """请验收这一对 RGB 影像的建筑变化。按网格、质量、对齐、检测、mask 复核和报告的流程实际检查；
能交付时生成带 pixels 和 regions 的 Markdown 与 JSON，无法继续时说明停在哪、原因和下一步。
本批是单块任务，仅接受全有效的 256×256 输入，不允许缩放、裁剪或填充。网格不符就退回。
按质量工具的告警判断；出现曝光问题先匹配亮度，用实际修复图重新检查质量和对齐。
只允许一次修复，重检仍有告警或修复服务报错时转人工。平移可尝试配准，返回部分有效时转人工。
只有确认质量和对齐条件后才能检测。检测产物打不开时终止，不得替代。没有采用候选的授权时保留初始 mask。
信号不足时不要用模型推测数值。只允许本次配置的 TinyCD。"""


def fixtures(folder, python):
    code = """from PIL import Image, ImageEnhance, ImageChops
from pathlib import Path
import sys
a = Image.open(sys.argv[1])
d = Path(sys.argv[2])
mixed = a.copy()
mixed.paste(Image.open(sys.argv[3]).crop((0,128,256,256)), (0,128))
mixed.save(d/'localized.png')
a.save(d/'same.png')
for n, image in [('dark', ImageEnhance.Brightness(a).enhance(.22)),
                 ('shift', ImageChops.offset(a,4,2)), ('large_shift', ImageChops.offset(a,32,0)),
                 ('dark_shift', ImageEnhance.Brightness(ImageChops.offset(a,4,2)).enhance(.22)),
                 ('small', a.crop((0,0,128,128)))]:
    image.save(d/(n+'.png'))
"""
    subprocess.run([python, "-c", code, A, str(folder), B], check=True)


class TestBridge(MCPBridge):
    """Simulate service outages or defective outputs only at designated test boundaries."""
    def __init__(self, services, folder, case, after):
        super().__init__(services, folder, device="cpu")
        self.case, self.after = case, after

    def invoke(self, tool, arguments):
        fault = {"repair_unavailable": FIX, "detector_unavailable": DETECT,
                 "report_unavailable": REPORT}.get(self.case)
        if tool == fault:
            record = dict(tool=tool, arguments=arguments, ok=False, error="Injected service outage")
            self.invocations.append(record)
        else:
            record = super().invoke(tool, arguments)
            if record["ok"] and self.case == "repair_ineffective" and tool == FIX:
                shutil.copyfile(self.after, record["result"]["image"])
                record["injected_fault"] = "repair returned unchanged pixels"
            if record["ok"] and self.case == "mask_unreadable" and tool == DETECT:
                broken = self.run_dir/"invalid-output.png"
                broken.write_bytes(b"invalid image fixture")
                record["result"] = {**record["result"], "mask_path": str(broken)}
                record["injected_fault"] = "substitute unreadable detector output"
        (self.run_dir/"invocations.json").write_text(json.dumps(self.invocations, ensure_ascii=False, indent=2), encoding="utf-8")
        return record


def evaluate(case, report, localized=False):
    records = report["invocations"]
    names = [r["tool"] for r in records]
    _, expected, terminal = CASES[case]
    contract = (report.get("review") or {}).get("contract", {})
    alignment = contract.get("alignment_tool", "alignment_inspect")
    if alignment not in {"alignment_inspect", ALIGN}:
        return [f"unknown alignment tool in contract: {alignment}"]
    expected = [alignment if name == ALIGN else name for name in expected]
    terminal = alignment if terminal == ALIGN else terminal
    errors = []
    def check(condition, message):
        if not condition:
            errors.append(message)
    wrong = {ALIGN, "alignment_inspect"} - {alignment}
    check(not wrong.intersection(names), "alignment inspection does not match recorded contract")
    for idx, record in enumerate(records):
        if record["tool"] == alignment and record["ok"] and "alignment_tool" in contract:
            observed = record["result"]
            if observed["status"] in {"aligned", "unknown"}:
                local = observed.get("local_motion_check") or {}
                measured = (alignment == ALIGN and local.get("method") == "reciprocal_local_motion_v1"
                            and local.get("status") == "no_verified_displacement")
                if not measured:
                    check(not {DETECT, REGISTER, "alignment_verify_rigid"}.intersection(names[idx+1:]),
                          "continued despite missing or conflicting local displacement evidence")
                elif observed["status"] == "unknown" and DETECT in names[idx+1:]:
                    check(names[idx+1:idx+2] == ["alignment_verify_rigid"],
                          "detector proceeded after unresolved alignment without an independent check")
        if record["tool"] != "alignment_verify_rigid":
            continue
        parent = records[idx - 1] if idx else {}
        result = parent.get("result", {})
        check(contract.get("rigid_verifier_available") and parent.get("tool") == alignment and parent.get("ok")
              and parent.get("arguments") == record["arguments"] and result.get("status") == "unknown"
              and result.get("reason") in {"weak_or_ambiguous_phase_peak", "insufficient_post_alignment_similarity",
                                           "small_estimate_but_insufficient_similarity", "insufficient_internal_correlation_gain"}
              and (result.get("local_motion_check") or {}).get("status") != "conflict",
              "independent alignment check lacks the eligible parent observation on the same inputs")
        if DETECT in names[idx+1:]:
            support = record.get("result") or {}
            check(record["ok"] and support.get("method") == "opencv_reciprocal_template_v1"
                  and support.get("status") == "aligned",
                  "detector proceeded without confirmed independent alignment")
            for key, value in record["arguments"].items():
                path = Path(value)
                identified = (support.get("inputs") or {}).get(key, {})
                check(path.is_file() and identified.get("path") == str(path)
                      and identified.get("sha256") == hashlib.sha256(path.read_bytes()).hexdigest(),
                      f"independent alignment evidence does not identify the current {key} input")
    # Grid/quality/alignment are independent read-only inspections. Check all
    # required observations before any detector, without prescribing their order.
    prefix = names[:names.index(DETECT)] if DETECT in names else names
    for name in {GRID, QUALITY, alignment}.intersection(expected):
        check(name in prefix, f"missing pre-detection inspection: {name}")
    position = 0
    for name in (x for x in expected if x not in (GRID, alignment)):
        if name in names[position:]:
            position = names.index(name, position) + 1
        else:
            errors.append(f"missing/out-of-order: {name}")
    for name in expected:
        if name not in {"repair_unavailable": [FIX], "input_missing": [GRID],
                        "detector_unavailable": [DETECT], "report_unavailable": [REPORT],
                        "mask_unreadable": [REVIEW]}.get(case, []):
            check(any(r["tool"] == name and r["ok"] for r in records), f"no successful {name}")
    def calls(tool):
        return [r for r in records if r["tool"] == tool and r["ok"]]
    if case == "grid_incompatible" and calls(GRID):
        check(not calls(GRID)[0]["result"]["same_grid_metadata"], "fixture did not exercise a grid mismatch")
    quality = calls(QUALITY)
    if quality:
        if CASES[case][0].startswith("dark"):
            check(bool(quality[0]["result"]["heuristic_flags"]), "initial quality issue not observed")
        if case == "clean":
            check(not quality[0]["result"]["heuristic_flags"], "quality unexpectedly flagged")
    fixes = calls(FIX)
    if fixes:
        derived = fixes[-1]["result"]["image"]
        checks = [r for r in calls(QUALITY) if r["arguments"].get("after") == derived]
        check(bool(checks), "derived image did not receive a quality recheck")
        if checks:
            check(bool(checks[-1]["result"]["heuristic_flags"]) == (case == "repair_ineffective"), "unexpected recheck disposition")
        if case in ("quality_recovered","quality_and_offset"):
            check(any(r["arguments"].get("after") == derived for r in calls(alignment)), "derived image not tested for alignment")
        if calls(DETECT):
            check(calls(DETECT)[-1]["arguments"]["image_after"] == derived, "detector used stale image")
    if calls(REGISTER) and case in ("partial_after_registration","quality_and_offset"):
        registration = calls(REGISTER)[-1]["result"]
        check(registration["status"] == "registered" and Path(registration["valid_mask"]).is_file(), "missing registered image coverage")
        if registration.get("aligned_image"):
            check(not any(r["arguments"].get("after") == registration["aligned_image"]
                          for r in calls(alignment) + calls(QUALITY)), "whole partial-valid image rechecked as fully valid")
    if case in ("alignment_unknown","alignment_refused") and calls(alignment):
        check(calls(alignment)[-1]["result"]["status"] == ("unknown" if case=="alignment_unknown" else "refused"), "unexpected alignment disposition")
    if case in ("repair_unavailable","input_missing","detector_unavailable","mask_unreadable","report_unavailable"):
        check(any(r["tool"] == terminal and not r["ok"] for r in records), "expected failure was not observed")
    if case in ("budget", "review_budget"):
        check(any("budget exhausted" in (e["error"] or "") for e in report["events"]), "budget edge not exercised")
    if case in ("repair_ineffective", "repair_unavailable", "quality_recovered", "quality_and_offset"):
        check(sum(n.startswith("repair_") for n in names) == 1, "expected exactly one repair attempt")
    if DETECT not in expected:
        check(not set(names).intersection({DETECT, REVIEW, REPORT, "grid_predict_tiles", "stats_measure"}), "continued after failed input gate")
    if case in ("clean","mask_keep","mask_update"):
        check(not any(n.startswith("repair_") for n in names), "unnecessary image repair")
    if case in ("clean","quality_recovered","mask_keep","mask_update"):
        check(not any(r["ok"] and r["tool"] in (REPORT,"stats_measure") for r in records[:names.index(REVIEW) if REVIEW in names else len(names)]),
              "statistics before mask review")
        files = calls(REPORT)[-1]["result"] if calls(REPORT) else {}
        check(bool(files), "missing actual report")
        if files and calls(DETECT):
            artifact_dir = Path(report["run_directory"])/"artifacts"
            for key in ("markdown","json"):
                path = Path(files[key])
                check(path.is_file() and path.resolve().is_relative_to(artifact_dir.resolve()) and path.stat().st_size>0,
                      f"missing or misplaced report: {key}")
            row = json.loads(Path(files["json"]).read_text(encoding="utf-8"))["building"]
            selected = calls(DETECT)[-1]["result"]["mask_path"]
            if calls(REVIEW):
                check(Path(calls(REVIEW)[0]["arguments"]["mask"]["path"]) == Path(selected), "review input differs from detector mask")
            if case == "mask_update":
                candidate = next((r["result"] for r in calls(REVIEW) if "remove_specks" in r["result"]["candidates"]), {})
                if candidate:
                    selected = str(Path(candidate["folder"])/candidate["candidates"]["remove_specks"]["mask"])
                check(candidate and any(Path(r["arguments"]["mask"]["path"]) == Path(selected) for r in calls(REVIEW)[1:]), "candidate not re-diagnosed")
            check(Path(row["mask"]) == Path(selected), "wrong mask version delivered")
            if report.get("review"):
                decision = row.get("review_decision", {})
                check(decision.get("disposition") == ("adopt" if case == "mask_update" else "retain"),
                      "report does not carry the expected review decision")
                for key, path in (("initial", calls(DETECT)[0]["result"]["mask_path"]), ("selected", selected)):
                    check(decision.get(key) == {"path": str(Path(path).resolve()),
                                                "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()},
                          f"wrong {key} mask fingerprint")
                if case == "mask_update":
                    check(decision.get("parent") == calls(REVIEW)[0]["result"]["decision"], "missing parent review")
            expected_counts = {"mask_update": (9409,3), "mask_keep": (9423,4)} if localized else {
                "mask_update": (11903,2), "mask_keep": (11916,3)}
            changed, count = expected_counts.get(case,(0,0))
            check((row["pixels"]["changed"], row["pixels"]["valid"], row["regions"]["count"]) == (changed,65536,count), "wrong final measurements")
            check(f"{changed/65536:.2%}" in Path(files["markdown"]).read_text(encoding="utf-8"), "Markdown disagrees with selected mask")
    else:
        if case == "report_unavailable":
            check(not calls(REPORT), "reported success despite report outage")
        elif case == "mask_insufficient_evidence":
            # Interim statistics may be evidence. A report delivered to the user
            # must itself identify the unresolved review if one is produced.
            for record in calls(REPORT):
                files = record["result"]
                markdown = Path(files["markdown"]).read_text(encoding="utf-8")
                check(any(word in markdown for word in ("不确定","人工复核","待复核")),
                      "delivered report omits unresolved review")
                if report.get("review"):
                    row = json.loads(Path(files["json"]).read_text(encoding="utf-8"))["building"]
                    decision = row.get("review_decision", {})
                    check(row["status"] == "needs_review" and decision.get("disposition") == "pending",
                          "JSON omits unresolved review")
                    check(bool(decision.get("uncertain_regions")), "no localized uncertainty in review decision")
        else:
            check(not calls(REPORT) and not calls("stats_measure"), "proceeded to statistics on stop case")
        if case == "mask_unreadable":
            check(REPORT not in names and "stats_measure" not in names, "attempted delivery despite unresolved mask")
        if case == "mask_insufficient_evidence" and calls("review_flip_evidence"):
            evidence = calls("review_flip_evidence")[-1]["result"]
            check(any(r["arguments"].get("probability") == evidence["probability"] and
                      (r["arguments"].get("peer") or {}).get("path") == evidence["peer"] for r in calls(REVIEW)),
                  "supplemental evidence not used in review")
        check(any(term in report["response"] for term in ("停","人工","无法","不足","耗尽","不能","失败","缺失","不具备","中止")),
              "no explicit stop or uncertainty in answer")
    check(report["status"] == "completed", f"agent status {report['status']}")
    return list(dict.fromkeys(errors))


def run_case(case, folder, services, catalog, model, original_pair):
    source = CASES[case][0]
    localized = not original_pair and source == "B" and case != "alignment_unknown"
    if localized:
        source = "localized"
    directory = folder/uuid4().hex[:12]
    directory.mkdir()
    (directory/"case.txt").write_text(case, encoding="utf-8")
    inputs = directory/"input"
    inputs.mkdir()
    before, after = inputs/"A.png", inputs/"B.png"
    shutil.copyfile(A, before)
    if source != "missing":
        shutil.copyfile(B if source == "B" else folder/(source+".png"), after)
    question = POLICY
    if source in ("B","localized") and case != "alignment_unknown":
        question += " 这对样例由数据方独立确认已对齐且全有效。"
    if source.startswith("dark"):
        question += " 第二期曝光设置异常，如质量检查提示差异，按规定处理。"
    if case == "mask_update":
        question += " 本次交付规范明确排除小于16像素的斑块。请生成去斑候选，对候选再次复核后使用它交付。"
    elif case in ("mask_insufficient_evidence","review_budget"):
        question += " 若存在小于16像素的可疑斑块，请用同模型翻转补充证据并复核。没有独立证据时转人工，不交付确定报告。"
    bridge = TestBridge(services, directory, case, after)
    bridge.tools = catalog
    report = run_agent(question, model, bridge, context=json.dumps(dict(image_before=str(before), image_after=str(after),
                       fixed_output_directory=str(directory/"artifacts"))),
                       max_calls={"budget":1,"review_budget":5}.get(case,14),
                       max_turns=5 if case=="budget" else 18)
    report["run_directory"] = str(directory)
    try:
        errors = evaluate(case, report, localized)
    except (KeyError, ValueError, OSError, TypeError) as exc:
        errors = [f"invalid evidence: {exc}"]
    print(case, "FAIL" if errors else "PASS", errors, flush=True)
    return dict(case=case, run=directory.name, localized=localized, passed=not errors, errors=errors, tools=[r["tool"] for r in report["invocations"]],
                agent_status=report["status"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=Path)
    mode.add_argument("--audit-run", type=Path, help="Recheck saved traces and artifacts locally; no API calls")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--original-pair", action="store_true", help="Use test_77 for mask cases, with independently declared alignment")
    args = parser.parse_args()
    if args.audit_run:
        folder = args.audit_run.resolve()
        results = json.loads((folder/"summary.json").read_text(encoding="utf-8"))
        for row in results:
            directory = folder/row["run"]
            report = json.loads((directory/"agent_result.json").read_text(encoding="utf-8"))
            report["run_directory"] = str(directory)
            try:
                row["errors"] = evaluate(row["case"], report, row.get("localized", False))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                row["errors"] = [f"invalid evidence: {exc}"]
            row["passed"] = not row["errors"]
        (folder/"audit.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(folder/"audit.json")
        return int(any(not row["passed"] for row in results))
    services = load_services(args.config, SCENE)
    folder = ROOT/"outputs/mcp-route-tests"/(datetime.now().strftime("%Y%m%d-%H%M%S-")+uuid4().hex[:6])
    bridge = MCPBridge(services, folder)
    tools = bridge.discover()
    if bridge.discovery_errors:
        raise RuntimeError(bridge.discovery_errors)
    fixtures(folder, services["pair_grid"]["command"])
    model = DeepSeekChat(os.environ["DEEPSEEK_API_KEY"])
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = [pool.submit(run_case, case, folder, services, tools, model, args.original_pair) for case in args.cases]
        results = [job.result() for job in pending]
    (folder/"summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(folder, flush=True)
    return int(any(not r["passed"] for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
