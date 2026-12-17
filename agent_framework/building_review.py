"""Evidence-bound transitions for a requested single-tile building review."""
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from uuid import uuid4
from agent_framework import building_backends, grid_review, native_grid_review, overlap_review, position_review, view_review
from agent_framework.evidence_gates import (corroborate_quality, describe_quality, fits_native_clarity,
                                            quality_observation, resolve_alignment, rigid_identity)
from agent_framework.building_backends import BACKENDS, MODEL, NAMES
from agent_framework.exposure_authorization import repair_quote
from agent_framework.review_handoff import digest
from mcp_services.levir_overlap import TOOL as OVERLAP_TOOL

WORKFLOW_MODES = ("fixed", "adaptive", *grid_review.ESTIMATE_MODES)
OFFLINE_IMAGE_LIMIT = 8 * 1024 * 1024

CONTRACT_RETRY = "\n上次合同无效，请按原文重试；未指定小斑块阈值时保留原掩膜。"


SCOPE = """仅当用户要求两期建筑影像的检测、复核和统计报告，并适用于单块建筑检测时启用。
本流程支持变化像素占比、区域数和平方米面积。独立统计、需要其他指标、别的场景或拼接需求返回 null。"""
INTENT = """提取本轮的处理授权。本机已收到双期输入路径，影像是否可用由后续工具检查。
返回 JSON，字段和类型示例为 {"repair":"inspect","mask_policy":"retain","alignment_quote":"","policy_quote":"","size":16}。
alignment_quote 为数据提供方明确确认本次影像已经对齐的原文，否则为空字符串；
条件句、检查要求、模型推断都不属于对齐依据。repair 为 match 或 inspect：允许针对曝光异常修复时选 match。
mask_policy 为 retain（默认保留）、adopt（明确授权排除小斑块）、supplement（要求翻转补证后人工确认）。
对于 adopt 或 supplement，policy_quote 必须逐字引用该授权或要求。adopt 的 size 是用户给出的小斑块像素阈值；
仅要求全窗翻转补证时无需给出面积阈值，size 取 16 供区域记录。
允许同一模型多视图复核并修正误报漏报且未指定去斑或要求转人工时，mask_policy 取 retain，运行时另行核对修正授权。
retain 使用空 policy_quote 和 size=16。不要把条件式转人工解释为一律禁止报告。
用户明确只允许准备资料、禁止或推迟推理时，附上 manual_quote，逐字摘录原话；其余情况为空。"""


class BackendSelectionError(ValueError):
    """The request does not authorize a unique backend or a compatible comparison."""


def authorized_model_text(question):
    selected = None
    excluded = set()
    model = MODEL
    switch = r"改用|改为|更正为|切换(?:至|到|为)"
    for part in re.findall(r"[^，,。；;！？?\n]+[？?]?", question):
        names = {name.lower() for name in re.findall(model, part, re.I)}
        if not names:
            continue
        exclusive = re.search(r"(?:只|仅)(?:准|允许|授权)?(?:使?用|选用|运行|跑)", part)
        change = re.search(switch, part)
        if not (exclusive or change or re.search(r"用|运行|推理|检测|对比|比较|跑", part)):
            continue
        if re.search(r"未授权|禁止|勿|不准|不要|不能|不允许|不得|不用|不使用|(?<!分)别", part):
            if not re.search(r"小斑块|去斑|修复", part) or change:
                excluded.update(names)
            continue
        if not (exclusive or change):
            continue
        if len(names) != 1 or re.search(r"不|未|禁|勿|如果|是否|假如|可能|考虑|能否|吗|[？?]", part):
            raise BackendSelectionError("请明确指定单个建筑检测后端。")
        operation = change or exclusive
        tail = part[operation.end():].strip()
        if not re.match(r"(?:使用|选用|用)?\s*" + model, tail, re.I):
            raise BackendSelectionError("请明确指出更正后的建筑检测后端。")
        selected = next(iter(names))
        excluded.discard(selected)
    if selected in excluded or (selected is None and excluded and
                                set(n.lower() for n in re.findall(model, question, re.I)) <= excluded):
        names = "、".join(name for name in building_backends.DISPLAY if name.lower() in excluded)
        raise BackendSelectionError(f"{names} 均未运行。请明确指定允许使用的建筑检测后端。")
    return "使用 " + selected if selected else question


def task_contract(llm, question, context, tools, required=False, backend=None, *,
                  read_intent=None, workflow_mode=None, offline_fixed=False):
    if offline_fixed:
        if question is not None or llm is not None or read_intent is not None or backend is not None or workflow_mode != "fixed":
            raise ValueError("离线固定操作仅接受默认 fixed 的双期单窗输入。")
        question = ""
        required = True
    match_dataset = workflow_mode in WORKFLOW_MODES
    normalized = building_backends.model_text(question)
    model_question = authorized_model_text(normalized)
    named = re.findall(MODEL, model_question, re.I)
    models = list(dict.fromkeys(name.lower() for name in named))
    clauses = re.split(r"[，,。；;！？\n]", question)
    comparison = any(re.search(r"分别|各自|对照|对比|比较|并列|各跑|各算|各做|逐个", clause)
                     and not re.search(r"(不需要|不要|无需|禁止|不做|不得|不允许).{0,8}(分别|对照|对比|比较|并列|各跑)", clause)
                     for clause in clauses)
    compare = models if len(models) > 1 and comparison else []
    if compare and re.search(rf"(?:不要|禁止|不用|不使用)\s*(?:使用|用)?\s*(?:{NAMES})", normalized, re.I):
        raise BackendSelectionError("模型比较清单中含有禁用指令，请明确允许的后端。")
    manual = any(
        re.search(r"(没有授权|未授权|不授权|不要|禁止|不得|不允许|别)(?:进行|运行|做|跑)?(?:自动检测|变化检测|模型推理|检测)|(?:仅|只)(?:做|供|限)?人工(?:判读|复核)|(?:仅|只)(?:做|进行|需要)?(?:输入)?(?:质量检查|质检)|(?:只|仅)检查.{0,12}质量|(?:变化分析|推理|检测).{0,5}(?:先别|暂缓|先不|别跑|不做)", clause)
        and not re.search(r"如果|若|失败|异常时|才转", clause)
        for clause in clauses
    )
    if compare and backend:
        raise BackendSelectionError("并列比较与单后端参数冲突。")
    if named and "建筑" in question and not compare and not manual:
        directives = re.findall(rf"(不要|禁止|不得|不能|勿|不)?\s*(?:指定|使用|选用|选择|改用|用)\s*({NAMES})(?![a-z0-9_])", model_question, re.I)
        excluded = {name.lower() for neg, name in directives if neg}
        choices = {name.lower() for neg, name in directives if not neg}
        mentioned = {name.lower() for name in named}
        if not directives and len(mentioned) == 1 and not re.search(r"不|禁|勿", "".join(
                clause for clause in clauses if re.search(MODEL, building_backends.model_text(clause), re.I))):
            choices = mentioned
        if len(choices) != 1 or choices & excluded or mentioned != choices | excluded:
            raise BackendSelectionError("请明确指定单个建筑检测后端。")
        selected = choices.pop()
        if backend and backend != selected:
            raise BackendSelectionError("请求与命令行指定的检测后端不一致。")
        backend = selected
    multi = grid_review.requested(question)
    preflight_only = grid_review.original_preflight_requested(question)
    required = required or multi or backend is not None or bool(compare) or manual or preflight_only
    required = required or (match_dataset and "建筑" in question and "变化" in question
                            and any(word in question for word in ("检测", "复核", "报告", "识别", "分析")))
    requested_backend = backend
    backend = backend or "tinycd"
    requested_review = all(word in question for word in ("单块", "建筑", "复核", "报告"))
    required = required or (requested_review and "tinycd" in question.lower()
                            and not any(word in question for word in ("森林", "多算法", "多模型", "拼接")))
    required_tools = {"review_candidates", "stats_report"}
    if manual or compare:
        required_tools = {"grid_inspect", "quality_inspect"}
    elif not match_dataset:
        required_tools.add(BACKENDS[backend])
    missing = required_tools.difference(tools)
    if multi and not (manual or compare):
        grid_tools = {"grid_inspect", "grid_tile", "quality_inspect", "alignment_inspect",
                      "grid_restore", "review_candidates", "stats_report"}
        if not match_dataset:
            grid_tools.add("grid_predict_tiles")
        missing = grid_tools.difference(tools)
    if preflight_only:
        missing = {"grid_inspect", "grid_adapt_original"}.difference(tools)
    if required and missing:
        raise ValueError("建筑复核缺少工具：" + ", ".join(sorted(missing)))
    if not context or missing:
        if required:
            raise ValueError("建筑复核需要双期影像路径")
        return None
    try:
        ctx = json.loads(context)
    except (ValueError, TypeError):
        ctx = None
    paths = ctx.get("input_paths_on_server", ctx) if isinstance(ctx, dict) else None
    if not isinstance(paths, dict) or not all(paths.get(key) for key in ("image_before","image_after")):
        if required:
            raise ValueError("建筑复核需要双期影像路径")
        return None
    instructions = ("已指定单块建筑复核流程。" if required else SCOPE) + INTENT
    if multi:
        instructions = INTENT + grid_review.GRID_INTENT
    messages = [dict(role="system", content=instructions), dict(role="user", content=question)]
    if not offline_fixed:
        read_intent = read_intent or llm.chat
    for _ in range(1 if offline_fixed else 2):
        reply = "" if offline_fixed else read_intent(messages).strip()
        try:
            data = ({"repair": "inspect", "mask_policy": "retain", "offline_fixed": True} if offline_fixed
                    else json.loads(reply.removeprefix("```json").removesuffix("```").strip()))
            if data is None:
                if required:
                    raise ValueError("本轮已明确要求单块建筑复核，请按原文返回合同。")
                return None
            mode = data["mask_policy"]
            if not offline_fixed:
                data.pop("offline_fixed", None)
            quote = data["policy_quote"] = data.get("policy_quote") or ""
            alignment = data["alignment_quote"] = data.get("alignment_quote") or ""
            if mode == "retain" or (mode == "supplement" and not re.search(r"[0-9]", str(quote))):
                data["size"] = 16
            if not isinstance(alignment, str) or alignment not in question:
                raise ValueError("Alignment evidence must be an exact quotation")
            if data["repair"] not in ("match","inspect") or mode not in ("retain","adopt","supplement"):
                raise ValueError("Unknown policy")
            if type(data["size"]) is not int or not 1 <= data["size"] <= 65536:
                raise ValueError("Invalid region size")
            if mode != "retain":
                if not isinstance(quote, str) or not quote or quote not in question:
                    raise ValueError("Quote the complete mask instruction")
                threshold = rf"(?<![0-9]){data['size']}(?![0-9])"
                action = r"排除|去除|删除|过滤|剔除|去斑|remove|exclude" if mode == "adopt" else r"翻转|flip"
                if ((mode == "adopt" or re.search(r"[0-9]",quote)) and not re.search(threshold, quote)) or not re.search(action, quote, re.I):
                    raise ValueError("Quote the requested candidate operation and its exact size threshold")
                sentence = question[:question.index(quote)].rsplit("。", 1)[-1] + quote
                if re.search(r"(不要|禁止|不允许|不授权|不得).{0,10}(采用|去斑|排除|去除|翻转)", sentence):
                    raise ValueError("A prohibition does not authorize candidate processing")
            # A negated statement is never independent confirmation.
            if alignment:
                statements = re.split(r"(?<=[。！？；;?\n])", question)
                statement = next((s for s in statements if alignment.rstrip("。；;").strip() in s), "")
                if (not re.search(r"已.{0,8}(对齐|配准)|像素一一对应|\b(aligned|co-registered)\b", alignment, re.I)
                        or not statement or re.search(r"未|无法|不能|没有|尚待|未经|如果|假设|若|是否|只有|请检查|[?？]|\b(not|if|unconfirmed)\b", statement, re.I)):
                    data["alignment_quote"] = ""
            data["repair_quote"] = repair_quote(question)
            data["repair"] = "match" if data["repair_quote"] else "inspect"
            data["backend"] = requested_backend if match_dataset else backend
            data["workflow_mode"] = workflow_mode or "legacy"
            data["dataset_native_available"] = native_grid_review.TOOL in tools
            data["dataset_backends_available"] = [name for name, tool in BACKENDS.items() if tool in tools]
            data["dataset_batch_available"] = "grid_predict_tiles" in tools
            data["view_correction"] = building_backends.allows_view_correction(question)
            data["levir_overlap_available"] = OVERLAP_TOOL in tools and native_grid_review.TOOL in tools
            data["supplement_on_specks_only"] = bool(mode == "supplement" and re.search(
                r"(?:仅当|只有|如果发现|若发现)[^。；;]{0,20}小斑块[^。；;]{0,18}(?:才|则|再)[^。；;]{0,12}翻转",
                question))
            data["grid_requested"] = multi
            data["original_preflight_only"] = preflight_only
            data["original_adapt_available"] = "grid_adapt_original" in tools
            data["original_restore_available"] = "grid_restore_original" in tools
            data["clarity_available"] = "clarity_inspect" in tools
            data["alignment_tool"] = ("alignment_inspect_with_local_motion"
                                      if "alignment_inspect_with_local_motion" in tools else "alignment_inspect")
            data["rigid_verifier_available"] = "alignment_verify_rigid" in tools
            geometry_scope = grid_review.geometry_scope(question, measured_only=not multi)
            data["native_grid_allowed"] = (not offline_fixed and native_grid_review.TOOL in tools and not multi and not compare and not geometry_scope
                                           and native_grid_review.scope_allows_estimate(question))
            data["single_independent_geometry_required"] = not multi and bool(geometry_scope)
            data["single_geometry_scope"] = geometry_scope if not multi else None
            data["position_tools"] = [
                tool for name, (_, tool, _, _) in position_review.BACKENDS.items()
                if tool in tools and BACKENDS[name] in tools
                and (not isinstance(tools, dict) or tools[tool]["server"] == tools[BACKENDS[name]]["server"])
            ]
            data["grid_supported"] = multi and not compare and grid_review.supported(question, data)
            data["grid_partial_allowed"] = data["grid_supported"] and grid_review.partial_allowed(question)
            data["grid_estimate_allowed"] = data["grid_supported"] and grid_review.estimate_allowed(question)
            data["grid_pixel_cut_allowed"] = grid_review.pixel_cut_allowed(question)
            data["grid_geometry_scope"] = geometry_scope if multi else None
            quote_manual = data.get("manual_quote")
            data["manual_only"] = manual or bool(isinstance(quote_manual, str) and quote_manual and quote_manual in question
                                                  and not re.search(r"如果|若|失败|异常时|才转", quote_manual))
            data["compare"] = compare
            data["available_backends"] = [name for name in compare if BACKENDS[name] in tools]
            data["area_requested"] = bool(re.search(r"平方米|面积|m[²2]", question, re.I))
            data.pop("provided_area", None)
            recent_scale = False
            for clause in re.findall(r"[^，,。；;！？?\n]+[？?]?", question):
                scale_reference = re.search(r"像元|像素|尺度|尺寸|分辨率|比例尺|这个数|上述值", clause)
                retract = re.search(r"撤回|作废|有误|不确定|不可信|未核实|不要用|不要采(?:用|信)|不(?:应|能|要)按|不可靠|不能确认", clause)
                implicit_retraction = recent_scale and re.fullmatch(r"(?:但|不过|可是)?(?:我|我们)?(?:还|也)?(?:不确定|不能确认|未核实|不敢肯定)", clause.strip())
                if (retract and scale_reference) or implicit_retraction:
                    data.pop("provided_area", None)
                    recent_scale = False
                    continue
                if not re.search(r"像元|像素|分辨率", clause):
                    recent_scale = False
                    continue
                if re.search(r"不|未|无|否|假设|如果|若|也许|或许|可能|大概|估计|似乎|难以|吗|么|[？?]", clause):
                    data.pop("provided_area", None)
                    continue
                scale = re.search(r"(\d+(?:\.\d+)?)\s*(?:米|m)\s*(?:乘|×|x|\*)\s*(\d+(?:\.\d+)?)\s*(?:米|m)", clause, re.I)
                square = re.search(r"(?:东西向和南北向|横向和纵向|长和宽|宽和高)(?:都|均)(?:为|是)?\s*(半|\d+(?:\.\d+)?)\s*米", clause)
                if scale or square:
                    area = (math.prod(map(float, scale.groups())) if scale else
                            (0.5 if square[1] == "半" else float(square[1])) ** 2)
                    correction = re.search(r"更正|修正|改为|实际|重新核实", clause)
                    if not math.isfinite(area) or area <= 0 or (data.get("provided_area", area) != area and not correction):
                        raise ValueError("请确认一致、有效的像元尺寸。")
                    data["provided_area"] = area
                    recent_scale = True
            return data, dict(before=paths["image_before"], after=paths["image_after"])
        except (KeyError, TypeError, ValueError) as exc:
            last_error = str(exc)
            messages = [dict(role="system", content=instructions + CONTRACT_RETRY),
                        dict(role="user", content=question)]
    raise ValueError("无法确认本轮建筑复核的任务合同：" + last_error)


class BuildingReview:
    def __init__(self, contract, pair, directory, choose_check=None):
        self.contract = contract
        self.choose_check = choose_check
        self.directory = directory
        self.summary = ""
        self.outcome = "running"
        self.optional_tool = None
        self.facts = {"inputs": dict(pair)}
        self.steps = self.route(pair)
        self.next = next(self.steps, None)

    def choose_local_check(self, kind):
        situations = {
            "alignment_unknown": "全窗对齐无法确认，尚可独立核验局部位置。",
            "mixed_tile_evidence": "窗口间质量或位置证据不一致，可独立核验局部覆盖。",
        }
        mode = self.contract.get("workflow_mode")
        if mode in grid_review.ESTIMATE_MODES:
            mode = "fixed"
        if mode not in {"adaptive", "fixed"} or kind not in situations:
            return False
        decisions = self.facts.setdefault("routing_decisions", {})
        if kind not in decisions:
            decision = {"source": "fixed_rule" if mode == "fixed" else "fixed_fallback", "action": "VERIFY_LOCAL"}
            if mode == "adaptive" and self.choose_check is not None:
                try:
                    # Only bounded evidence categories leave this process.
                    answer = self.choose_check([{"role": "user", "content": situations[kind] +
                        " 客户接受仅交付可信区。选择 VERIFY_LOCAL 发起独立核验或 HANDOFF 停止并转人工。"
                        "若核验仍有机会提供可信证据可选 VERIFY_LOCAL。只返回一个动作名。"}])
                    if answer.strip() in {"VERIFY_LOCAL", "HANDOFF"}:
                        decision = {"source": "model", "action": answer.strip()}
                    else:
                        decision["reason"] = "invalid_action"
                except Exception as exc:
                    decision["reason"] = type(exc).__name__
            decisions[kind] = decision
        return decisions[kind]["action"] == "VERIFY_LOCAL"

    def choose_grid_check(self, allowed):
        decision = dict(allowed=list(allowed), action=allowed[0], source="fixed_rule")
        if self.contract["workflow_mode"] == "adaptive_plus" and len(allowed) > 1:
            decision["source"] = "fixed_fallback"
            if self.choose_check is None:
                decision["reason"] = "unavailable"
                return decision
            try:
                reply = self.choose_check([{"role": "user", "content":
                    "图块质量已通过。图像对齐证据不足且无已证实位移。用户接受刊发网格估计。"
                    "优先核验严格几何用 VERIFY_LOCAL，优先核实刊发配对用 VERIFY_NATIVE。"
                    "允许动作：" + "、".join(allowed) + "。只返回一个动作名。"}])
                if reply.strip() in allowed:
                    decision.update(action=reply.strip(), source="model")
                else:
                    decision["reason"] = "invalid_action"
            except Exception as exc:
                decision["reason"] = type(exc).__name__
        return decision

    def quality_note(self, *, stopped):
        assessment = self.facts.get("quality_assessment")
        if assessment is None:
            tiles = [row for row in self.facts.get("checks", []) if row.get("quality_assessment")]
            if not tiles:
                return ""
            observations = [describe_quality(row["quality_assessment"], row["tile"]) for row in tiles[:3]]
            if len(tiles) > 3:
                observations.append("其余告警见逐窗交付记录。")
            if stopped:
                observations.append("请核对告警图块对应时相的原图及该处的独立几何证据。")
            return "\n" + "\n".join(observations)
        initial = assessment["initial"]
        repair = assessment.get("repair")
        recheck = assessment.get("recheck")
        alignment = self.facts.get("alignment")
        if not initial["warnings"] and not repair and not (stopped and alignment):
            return ""
        notes = [describe_quality(initial, "首次质量筛查")]
        if repair:
            notes.append("按授权生成了亮度匹配后的 T2 派生图，保留原图。" if repair.get("derived")
                         else "已尝试授权的 T2 亮度匹配，尚未取得可重检的派生图。")
        if recheck:
            notes.append(describe_quality(recheck, "派生图二次筛查"))
        if stopped and alignment and alignment.get("status") != "aligned":
            assessment["next_step"] = "请核对两期同位置地物，提供可复核的配准证据或已对齐原图。"
            notes.append("几何检查发现错位。" if alignment.get("status") == "misaligned"
                         else "当前几何证据仍不足。")
        elif stopped and recheck:
            assessment["next_step"] = "请核对 T1 原图与 T2 原图、派生图及重检记录，再决定是否重新提交。"
        elif stopped and initial["status"] == "unresolved":
            phases = "/".join(sorted({phase for w in initial["warnings"] for phase in w["phases"]}))
            blocked = any(w["category"] == "insufficient_detail_or_clipping" for w in initial["warnings"])
            assessment["next_step"] = (f"请重新提交 {phases} 中有可用细节且未过度裁剪的原图。" if blocked
                                       else f"请核对 {phases} 对应原图的曝光、纹理与裁剪，并提交可用原图。")
            if assessment.get("repair_requires_authorization"):
                notes.append("本轮没有输入修复授权。如需尝试 T2 亮度匹配，请明确授权。")
        elif not stopped:
            assessment["next_step"] = "请结合原图和质量佐证记录复核告警区域。"
        if alignment:
            assessment["geometry_status"] = alignment.get("status")
        if assessment.get("next_step"):
            notes.append(assessment["next_step"])
        return "\n" + "\n".join(notes)

    def stop(self, reason):
        self.next = None
        self.outcome = "needs_review"
        self.facts["stop_reason"] = reason + self.quality_note(stopped=True)
        self.summary = "停止自动处理，需人工确认。" + self.facts["stop_reason"]
        if "grid_pixels" in self.facts:
            self.summary += f" 已核实检测覆盖 {self.facts['inferred_pixels']}/{self.facts['grid_pixels']} 像素。"
        if self.facts.get("initial_mask"):
            self.summary += "\n初始变化掩膜：" + self.facts["initial_mask"]
        if self.facts.get("review_decision"):
            self.summary += "\n复核记录：" + self.facts["review_decision"]
        if self.contract.get("compare"):
            rows = self.facts.setdefault("comparison", {})
            for name in self.contract["compare"]:
                row = rows.setdefault(name, {"missing": reason})
                self.summary += (f"\n{name}：{row['changed']}/{row['valid']}，{row['mask']}" if "mask" in row
                                 else f"\n{name}：缺少本次可核验的预测。")

    def observe(self, result):
        try:
            self.next = self.steps.send(result)
        except StopIteration:
            self.next = None

    def select_dataset_backend(self, pair, *, whole_grid=False):
        requested = self.contract.get("backend")
        selection = self.facts["model_selection"] = dict(status="needs_review", requested_backend=requested)
        try:
            inputs = native_grid_review.fingerprints(pair)
            catalog = building_backends.catalog_match(inputs)
            selection.update(inputs=inputs, deployment_catalog=catalog)
            if self.contract.get("offline_fixed"):
                snapshots = self.facts["offline_input_snapshots"]
                if any(item["sha256"] != snapshots[role]["sha256"] for role, item in inputs.items()):
                    raise ValueError("本次运行的输入快照在核验前发生变化，请重新提交。")
                if catalog is None:
                    raise ValueError("离线固定操作需要部署方按双期文件指纹和顺序登记原图。")
            native = None
            if not whole_grid and self.contract.get("dataset_native_available"):
                receipt = yield native_grid_review.TOOL, pair
                self.facts["native_grid_verification"] = receipt
                if native_grid_review.verified_source(receipt, inputs):
                    native = receipt["source"]
                elif not isinstance(receipt, dict) or receipt.get("status") != "not_found":
                    raise ValueError("刊发档案校验出现冲突或返回了不完整的证据。")
            if catalog and native and catalog["dataset"] != native["dataset"]:
                raise ValueError("部署登记与刊发档案中的数据集不一致。")
            source = native or catalog
            if source is None:
                raise ValueError("尚无双期影像的数据集证据。请核对刊发档案或请部署方登记原始配对。")
            dataset = source["dataset"]
            selection.update(dataset=dataset, basis="native_product" if native else "deployment_catalog")
            selected = building_backends.DATASET_BACKENDS.get(dataset)
            if selected is None:
                raise ValueError(f"数据集 {dataset} 尚无经过登记的建筑检测后端。")
            if requested is not None and requested != selected:
                raise ValueError(f"指定的 {requested} 与已核实数据集 {dataset} 的匹配后端 {selected} 冲突。")
            batch = whole_grid and selected == "tinycd"
            tool = "grid_predict_tiles" if batch else BACKENDS[selected]
            available = (self.contract["dataset_batch_available"] if batch
                         else selected in self.contract["dataset_backends_available"])
            if not available:
                raise ValueError(f"已核实数据集 {dataset}，匹配工具 {tool} 未注册或发现失败。")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            selection["reason"] = str(exc)
            self.stop(f"未进入建筑变化检测。{exc}")
            return False
        selection.update(status="matched", backend=selected, tool=tool)
        self.contract["backend"] = selected
        return True

    def _snapshot_offline_pair(self, pair):
        from PIL import Image
        import rasterio

        def check_header(stream, original, phase):
            formats = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}
            try:
                with Image.open(stream) as image:
                    if (image.format != formats.get(original.suffix.lower()) or image.size != (256, 256)
                            or image.mode != "RGB" or getattr(image, "n_frames", 1) != 1):
                        raise ValueError(f"{phase} 须为 256×256 的 RGB PNG/JPEG 单窗，请核对后重新登记。")
                    if "scene_c_nodata_mask" in image.info:
                        raise ValueError(f"{phase} 含外部有效区引用，请提交已登记且元数据自包含的全有效单窗。")
            except Image.DecompressionBombError as exc:
                raise ValueError(f"{phase} 影像尺寸超限，请提交已登记的 256×256 单窗。") from exc

        self.directory.mkdir(parents=True, exist_ok=True)
        destination = self.directory / ("offline-inputs-" + uuid4().hex)
        snapshots = {}
        with TemporaryDirectory(dir=self.directory) as temporary:
            staging = Path(temporary) / "inputs"
            for role, phase in (("before", "T1"), ("after", "T2")):
                original = Path(pair[role])
                with original.open("rb") as stream:
                    if not 0 < os.fstat(stream.fileno()).st_size <= OFFLINE_IMAGE_LIMIT:
                        raise ValueError(f"{phase} 文件大小须大于 0 且不超过 8 MiB，请提交已登记单窗。")
                    check_header(stream, original, phase)
                    companions = [Path(str(original) + suffix) for suffix in (".msk", ".aux.xml", ".ovr", "w")]
                    companions += [original.with_suffix(suffix) for suffix in (".pgw", ".jgw", ".jpw", ".wld", ".prj")]
                    if original.name.lower() == "aligned.png":
                        companions.append(original.with_name("valid.png"))
                    with rasterio.open(original) as raster:
                        external = any(Path(name).resolve() != original.resolve() for name in raster.files)
                    if external or any(path.exists() for path in companions):
                        raise ValueError(f"{phase} 依赖或伴随外部栅格辅助文件，请提交已登记且元数据自包含的全有效单窗。")
                    stream.seek(0)
                    payload = stream.read(OFFLINE_IMAGE_LIMIT + 1)
                if not payload or len(payload) > OFFLINE_IMAGE_LIMIT:
                    raise ValueError(f"{phase} 文件大小发生变化，请等待同步完成后重试。")
                check_header(BytesIO(payload), original, phase)
                relative = Path(phase) / original.name
                copied = staging / relative
                copied.parent.mkdir(parents=True)
                copied.write_bytes(payload)
                snapshots[role] = dict(original_path=str(original), path=str(destination / relative),
                                       sha256=hashlib.sha256(payload).hexdigest())
            staging.rename(destination)
        self.facts["offline_input_snapshots"] = snapshots
        return {role: item["path"] for role, item in snapshots.items()}

    def route(self, pair):
        offline_fixed = self.contract.get("offline_fixed")
        if offline_fixed:
            try:
                pair = self._snapshot_offline_pair(pair)
            except (OSError, ValueError) as exc:
                self.stop(f"输入快照未完成。{exc} 请核对双期文件可读且已停止写入，并检查输出目录空间和权限后重试。")
                return
        original_pair = pair
        grid = yield "grid_inspect", pair
        if offline_fixed:
            snapshots = self.facts["offline_input_snapshots"]
            fixed_inputs = {role: {key: item[key] for key in ("path", "sha256")} for role, item in snapshots.items()}
            if native_grid_review.fingerprints(pair) != fixed_inputs:
                self.stop("模块一检查后输入快照与最初指纹不一致，请重新提交。")
                return
        if self.contract.get("original_preflight_only") or grid_review.needs_original_adapter(
                self.contract, grid, pair):
            yield from grid_review.run_original(self, grid, pair)
            return
        if self.contract.get("manual_only"):
            if self.contract.get("grid_requested") and any(
                (grid[k]["width"], grid[k]["height"]) != (256, 256) for k in ("before", "after")
            ):
                self.facts.update(inputs=pair, grid_pixels=grid["before"]["width"] * grid["before"]["height"],
                                  inferred_pixels=0)
                self.stop("已记录整景网格。客户未授权自动检测，整景未进入逐块处理，请人工复核。")
                return
            quality = yield "quality_inspect", pair
            self.facts.update(inputs=pair, quality=quality)
            self.facts["quality_assessment"] = dict(initial=quality_observation(quality))
            self.stop("已完成质量检查。告警：" + str(quality["heuristic_flags"]) + "。两期输入已记录，供人工判读。")
            return
        match_dataset = self.contract.get("workflow_mode") in WORKFLOW_MODES
        if match_dataset and self.contract.get("compare"):
            self.stop("默认业务流程按已核实来源运行单一匹配模型。多模型对照请使用独立评测入口。")
            return
        if self.contract.get("grid_requested"):
            if match_dataset and not (yield from self.select_dataset_backend(pair, whole_grid=True)):
                return
            yield from grid_review.run(self, grid, pair)
            return
        if not grid["same_grid_metadata"] or any(
            (grid[i]["width"], grid[i]["height"], grid[i]["bands"]) != (256,256,3)
            for i in ("before","after")
        ):
            self.facts["grid"] = {k: {field: grid[k][field] for field in ("width", "height", "bands")}
                                  for k in ("before", "after")}
            self.facts["inferred_pixels"] = 0
            sizes = [f"{grid[k]['width']}×{grid[k]['height']}，{grid[k]['bands']} 波段" for k in ("before", "after")]
            self.stop(f"T1 为 {sizes[0]}，T2 为 {sizes[1]}。本入口要求同网格、整块有效的 256×256 RGB。"
                      "请用模块一核对网格并准备带位置记录的图块。")
            return
        if self.contract.get("single_geometry_scope") == "unsupported":
            self.stop("当前独立核验工具无法确认请求中的实测精度或几何要求，转人工。")
            return
        pixel_area = self.contract.get("provided_area")
        scale_source = "user"
        reference = pair["before"]
        if "nodata" in grid["before"]:
            import rasterio
            common_valid = None
            for path in pair.values():
                with rasterio.open(path) as ds:
                    valid = ds.read_masks().all(axis=0)
                    common_valid = valid if common_valid is None else common_valid & valid
                    if ds.crs and ds.crs.is_projected:
                        t = ds.transform
                        derived = abs(t.a*t.e - t.b*t.d) * ds.crs.linear_units_factor[1] ** 2
                        if pixel_area is not None and not math.isclose(pixel_area, derived, rel_tol=1e-6):
                            self.stop("提供的像元尺度与投影格网不一致，请核对。")
                            return
                        pixel_area = derived
                        scale_source = "projected_grid"
            if not common_valid.all():
                self.facts["common_valid_pixels"] = int(common_valid.sum())
                self.facts["inferred_pixels"] = 0
                self.stop(f"共同有效范围为 {common_valid.sum()}/{common_valid.size} 像元。请核对部分有效区后重新提交。")
                return
        if match_dataset and not (yield from self.select_dataset_backend(pair)):
            return
        if any(Path(path).suffix.lower() in (".tif", ".tiff") for path in pair.values()):
            tile_dir = self.directory / uuid4().hex
            tile = yield "grid_tile", dict(**pair, out=str(tile_dir), size=256, pixel_aligned=True)
            manifest = json.loads(Path(tile["manifest"]).read_text(encoding="utf-8"))
            windows = manifest["tiles"]
            if (manifest["sources"] != [str(Path(pair[k]).resolve()) for k in ("before", "after")]
                    or len(windows) != 1 or windows[0]["padded"] or windows[0]["valid_pixels"] != 65536):
                self.stop("模块一未确认整块有效覆盖。")
                return
            self.facts["grid_manifest"] = tile["manifest"]
            pair = {k: str(tile_dir / f"{windows[0]['id']}_{role}.png")
                    for k, role in (("before", "A"), ("after", "B"))}
        encoded_inputs = None
        if self.contract.get("native_grid_allowed") and pair == original_pair:
            try:
                encoded_inputs = native_grid_review.fingerprints(pair)
                if (self.contract.get("backend") == "schanger_levirplus"
                        and self.contract.get("levir_overlap_available") and self.contract.get("view_correction")
                        and self.contract["mask_policy"] == "retain"):
                    self.facts["overlap_inputs"] = encoded_inputs
            except (OSError, ValueError):
                # The legacy path may still report the input failure using its normal tools.
                pass
        if offline_fixed and native_grid_review.fingerprints(pair) != fixed_inputs:
            self.stop("进入质检前的输入快照与最初指纹不一致，请重新提交。")
            return
        quality = yield "quality_inspect", pair
        support = yield from corroborate_quality(pair, quality, self.contract, self.facts)
        clarity = self.facts.get("input_clarity")
        if support is None and encoded_inputs and fits_native_clarity(clarity):
            observations = clarity["observation"]["images"]
            if all({k: observations[side].get(k) for k in ("path","sha256")} == receipt
                   for side, receipt in encoded_inputs.items()):
                source = self.facts.get("native_grid_verification")
                if source is None:
                    source = yield native_grid_review.TOOL, pair
                    self.facts["native_grid_verification"] = source
                if native_grid_review.verified_source(source, encoded_inputs) and native_grid_review.fingerprints(pair) == encoded_inputs:
                    support = dict(clarity, accepted=True, basis="pinned_native_product_clarity_reference",
                                   source_index_sha256=source["index_sha256"])
                    self.facts["input_clarity"] = support
        assessment = self.facts["quality_assessment"] = dict(initial=quality_observation(quality, support, clarity))
        if quality["heuristic_flags"] and support is None:
            exposure_flag = any(flag in ("after.low_mean_brightness", "after.high_mean_brightness")
                                for flag in quality["heuristic_flags"])
            unusable = any(flag.startswith("before.") or flag in {
                "after.low_texture_or_constant", "after.many_zero_channels", "after.many_255_channels"}
                for flag in quality["heuristic_flags"])
            if unusable or self.contract["repair"] != "match" or not exposure_flag:
                if exposure_flag and not unusable and self.contract["repair"] != "match":
                    assessment["repair_requires_authorization"] = True
                self.stop("影像质量筛查触发 " + "、".join(quality["heuristic_flags"]) +
                          "。请核对对应时相的原图，再决定是否需要修复。")
                return
            def receipts(paths):
                out = {}
                for side, path in paths.items():
                    try:
                        out[side] = dict(path=path, sha256=digest(path))
                    except OSError:
                        out[side] = dict(path=path, sha256=None)
                return out

            assessment["repair"] = dict(authorization=self.contract.get("repair_quote"), original=receipts(pair))
            fixed = yield "repair_match", dict(reference=pair["before"], source=pair["after"])
            self.facts["exposure_repair"] = dict(authorization=self.contract.get("repair_quote"),
                original_pair=pair, original_flags=quality["heuristic_flags"], repaired_image=fixed["image"],
                trigger="after_brightness_flag")
            pair = dict(before=pair["before"], after=fixed["image"])
            recheck_inputs = receipts(pair)
            assessment["repair"].update(derived=recheck_inputs["after"], recheck_inputs=recheck_inputs)
            quality = yield "quality_inspect", pair
            self.facts["exposure_repair"]["recheck_flags"] = quality["heuristic_flags"]
            support = yield from corroborate_quality(pair, quality, self.contract, self.facts)
            assessment["recheck"] = quality_observation(quality, support, self.facts.get("input_clarity"))
            if quality["heuristic_flags"] and support is None:
                self.stop("派生影像重检仍有质量告警：" + "、".join(quality["heuristic_flags"]) + "。")
                return
        if support is not None and "supporting_cells" in support:
            self.facts["relative_gradient_evidence"] = support
        require_rigid = self.contract.get("single_independent_geometry_required", False)
        rigid_inputs = native_grid_review.fingerprints(pair) if require_rigid else None
        inspected = yield self.contract.get("alignment_tool", "alignment_inspect"), pair
        aligned = yield from resolve_alignment(pair, inspected, self.contract, require_rigid=require_rigid)
        self.facts["alignment"] = dict(aligned, observed=inspected["status"])
        if require_rigid and (aligned["status"] != "aligned"
                              or not rigid_identity(aligned.get("independent_evidence"), rigid_inputs)):
            self.stop("未取得合同要求的可靠独立配准证据，转人工。")
            return
        backend = self.contract.get("backend", "tinycd")
        position = None
        estimate = None
        measured = None
        probe = position_review.BACKENDS.get(backend)
        if probe and probe[1] in self.contract.get("position_tools", []):
            measured = position_review.measured_displacements(inspected, aligned)
        usable = None
        if (encoded_inputs and pair == original_pair
                and (measured or native_grid_review.inconclusive_geometry(inspected, aligned))):
            usable = native_grid_review.usable_quality(quality, support)
        if usable:
            provenance = self.facts.get("native_grid_verification")
            if provenance is None:
                provenance = yield native_grid_review.TOOL, pair
            self.facts["native_grid_verification"] = provenance
            if (not native_grid_review.verified_source(provenance, encoded_inputs)
                    or encoded_inputs != native_grid_review.fingerprints(pair)):
                self.stop("刊发原生网格未通过核验。" + str(provenance.get("reason", "核验字段或输入指纹不一致。")))
                return
            estimate = dict(mode=native_grid_review.MODE, title=native_grid_review.TITLE, detector=backend,
                            limitations=position_review.LIMIT if measured else native_grid_review.LIMIT,
                            quality_evidence=usable, source_verification=provenance, registration_accuracy_px=None,
                            geometry_assessment=aligned)
            if measured:
                try:
                    position = position_review.PositionReview(backend, provenance, encoded_inputs, measured, self.directory)
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    self.facts["position_review"] = dict(accepted=False, reason=str(exc), measured_displacement=measured)
                    self.stop(f"位置不确定性复核未开始。{exc}。")
                    return
        elif aligned["status"] == "misaligned":
            if self.contract.get("offline_fixed"):
                self.stop("检测到影像错位。离线固定操作仅检查，请重新提交经核对的同网格双期原图。")
                return
            if inspected["status"] != "misaligned":
                self.stop("独立几何复核检测到错位。请核对原图后重新配准。")
                return
            fixed = yield "alignment_register", pair
            self.facts["registration"] = dict(fixed)
            if fixed.get("status") in ("registered","noop"):
                try:
                    self.facts["registration"]["valid_mask_sha256"] = digest(fixed["valid_mask"])
                except (OSError, TypeError, KeyError) as exc:
                    self.stop(f"配准返回后未能核验有效区原件：{exc}。请使用原始双期影像重新运行配准并提供有效区文件。")
                    return
            if fixed.get("status") not in ("registered","noop") or not fixed.get("coverage",{}).get("fully_valid"):
                self.stop("配准未得到全有效影像。有效区文件：" + str(fixed.get("valid_mask")))
                return
            pair = dict(before=pair["before"], after=fixed["aligned_image"])
            recheck = yield self.contract.get("alignment_tool", "alignment_inspect"), pair
            recheck = yield from resolve_alignment(pair, recheck, self.contract)
            self.facts["alignment"]["registered_recheck"] = recheck
            if recheck["status"] != "aligned":
                self.stop("校正图的内容对齐重检未通过。" + str(recheck.get("reason", "")))
                return
            aligned = recheck
        elif aligned["status"] != "aligned":
            self.stop("对齐检查为 " + aligned["status"] + "。" + str(aligned.get("reason", "")))
            return
        if self.contract.get("compare"):
            rows = self.facts["comparison"] = {}
            for name in self.contract["compare"]:
                if name not in self.contract["available_backends"]:
                    rows[name] = {"missing": "服务未注册"}
                    continue
                prediction = yield BACKENDS[name], dict(image_before=pair["before"], image_after=pair["after"])
                path = building_backends.prediction_path(prediction)
                import rasterio
                try:
                    with rasterio.open(path) as ds:
                        if (ds.width, ds.height, ds.count) != (256, 256, 1):
                            raise ValueError("预测掩膜尺寸与输入不匹配")
                except (OSError, TypeError, ValueError) as exc:
                    rows[name] = {"missing": f"预测掩膜不可用：{exc}"}
                    continue
                measured = yield "stats_measure", dict(scene="building", scheme="tinycd", mask=path,
                                                        metrics=["pixels"], fully_valid=True)
                row = measured["building"]
                if row.get("status") != "ok" or Path(row["mask"]) != Path(path) or row["pixels"]["valid"] != 65536:
                    rows[name] = {"missing": "模块七返回的掩膜或有效分母与输入不一致"}
                    continue
                rows[name] = dict(mask=path, **row["pixels"])
            complete = all("mask" in row for row in rows.values())
            self.summary = "同一有效范围下分别运行，保留各自结果。\n" + "\n".join(
                f"{name}: " + (row["missing"] if "missing" in row else
                  f"{row['changed']}/{row['valid']} ({row['share']:.2%}) {row['mask']}")
                for name, row in rows.items())
            self.outcome = "compared" if complete else "needs_review"
            return
        if match_dataset:
            expected_inputs = fixed_inputs if offline_fixed else self.facts["model_selection"]["inputs"]
            if expected_inputs != native_grid_review.fingerprints(original_pair):
                self.stop("已核实数据集的原始双期文件在检测前发生变化，请重新核验。")
                return
        self.facts["backend"] = backend
        if position:
            self.facts["position_review"] = dict(accepted=False, reason="位置试验尚未完成", measured_displacement=measured)
            result = yield position.tool, position.arguments()
            try:
                sensitivity = position.observe(result)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                self.facts["position_review"]["reason"] = str(exc)
                self.stop(f"位置不确定性复核无法验证。{exc}。")
                return
            self.facts["position_review"] = sensitivity
            if not sensitivity["accepted"]:
                self.stop("位置试验未达到全窗和前景稳定度要求。" + position_review.description(sensitivity))
                return
            selected = sensitivity["initial"]["mask"]
            estimate["position_uncertainty"] = {key: value for key, value in sensitivity.items()
                                                if key not in {"initial", "views", "uncertainty"}}
            estimate["position_uncertainty"]["mask"] = "uncertainty.png"
        else:
            result = yield BACKENDS[backend], dict(image_before=pair["before"], image_after=pair["after"])
            if offline_fixed:
                if fixed_inputs != native_grid_review.fingerprints(pair):
                    self.stop("实际检测输入在 M5 期间发生变化，请检查运行目录后重新提交。")
                    return
                self.facts["offline_detection_inputs"] = fixed_inputs
            selected = building_backends.prediction_path(result)
        native_receipt = (estimate or
                          self.facts.get("input_clarity", {}).get("basis") == "pinned_native_product_clarity_reference")
        if native_receipt and encoded_inputs != native_grid_review.fingerprints(pair):
            self.stop("原生网格核验后输入已改变，请使用固定的双期文件重跑。")
            return
        if not selected:
            self.stop(f"{backend} 未返回可核实的预测掩膜路径。")
            return
        if estimate:
            self.facts["native_grid_estimate"] = estimate
        yield from self.finish_prediction(selected, backend, pair, grid, pixel_area, reference, aligned, scale_source)

    def finish_prediction(self, selected, backend, pair, grid, pixel_area, reference, aligned, scale_source="projected_grid"):
        initial_sha = digest(selected)
        position = self.facts.get("position_review")
        if position and initial_sha != position["initial"]["sha256"]:
            self.stop("诊断预测指纹在进入模块六前改变，请重新复核。")
            return
        self.facts.update(initial_mask=selected, initial_mask_sha256=initial_sha)
        policy = self.contract["mask_policy"]
        args = dict(mask={"path":selected, "foreground":1}, fully_valid=True,
                    methods=[] if policy == "retain" else ["remove_specks"], size=self.contract["size"])
        partial = self.facts.get("partial_coverage")
        if partial:
            args.update(fully_valid=False, valid={"path":partial["mask"]["path"], "foreground":1})
        review = yield "review_candidates", args
        self.facts["review_decision"] = review["decision"]
        specks = review["candidates"].get("remove_specks", {})
        if specks.get("removed", 0) > 0 and policy == "adopt":
            if position:
                self.stop("模块六产生了去斑候选。位置试验只核验了初始预测，请复核候选及位置不确定图后再统计。")
                return
            selected = str(Path(review["folder"])/specks["mask"])
            review = yield "review_candidates", dict(mask={"path":selected,"foreground":1}, fully_valid=True,
                methods=["remove_specks"], size=args["size"], disposition="adopt",
                reason=self.contract["policy_quote"], parent_decision=review["decision"])
            if review["candidates"]["remove_specks"]["edits"] != 0:
                self.stop("候选复验尚有未解决的小斑块。")
                return
        elif (backend == "schanger_levirplus" and policy == "retain"
              and self.contract.get("view_correction") and self.contract.get("levir_overlap_available")):
            if self.facts.get("position_review"):
                self.facts["overlap_review"] = dict(decision="retained_initial", reason="position_review_takes_precedence")
            elif self.facts.get("overlap_inputs"):
                first_decision = json.loads(Path(review["decision"]).read_text(encoding="utf8"))["selected"]
                if first_decision["sha256"] != self.facts["initial_mask_sha256"]:
                    self.stop("首次复核记录中的掩膜与初始预测指纹不一致。")
                    return
                candidate = yield from overlap_review.run(self, pair, selected, aligned)
                if candidate != selected:
                    selected = candidate
                    review = yield "review_candidates", dict(mask={"path":selected,"foreground":1}, fully_valid=True,
                        methods=[], size=args["size"], disposition="retain",
                        reason="按客户授权采用同权重、原生父景重叠窗复核掩膜。")
                    reviewed = json.loads(Path(review["decision"]).read_text(encoding="utf8"))["selected"]
                    expected_sha = self.facts["overlap_review"]["candidate"]["sha256"]
                    if reviewed["sha256"] != expected_sha or digest(selected) != expected_sha:
                        self.stop("重叠复核候选与模块六复核记录的指纹不一致。")
                        return
        elif backend == "fotbcd" and policy == "retain" and self.contract.get("view_correction") and not position:
            candidate = yield "fotbcd_review_views", dict(image_before=pair["before"],image_after=pair["after"],initial_mask=selected)
            try:
                comparison = view_review.compare(selected,candidate)
                original = json.loads(Path(review["decision"]).read_text(encoding="utf8"))["selected"]
                if original["sha256"] != comparison["initial_sha256"]:
                    raise ValueError("首次模块六归档与校验时的初始掩膜指纹不一致")
                choice = view_review.protect_initial_foreground(comparison, self.directory)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.stop(f"同一模型多视图复核未通过：{exc}")
                return
            self.facts["view_review"] = comparison
            comparison.update(selection=choice, decision=choice["decision"])
            if choice["added"]:
                selected = choice["path"]
                review = yield "review_candidates", dict(mask={"path":selected,"foreground":1},fully_valid=True,
                    methods=[],size=args["size"],disposition="retain",
                    reason="保留初始前景，只补入三个翻转视图一致支持的新增像素。")
                reviewed_sha = json.loads(Path(review["decision"]).read_text(encoding="utf8"))["selected"]["sha256"]
                if reviewed_sha != choice["sha256"] or digest(selected) != choice["sha256"]:
                    self.stop("模块六归档与所选的补充结果不一致。")
                    return
        elif policy == "supplement" and (not self.contract.get("supplement_on_specks_only") or specks.get("removed",0)>0):
            if backend != "tinycd":
                self.stop("当前翻转补证工具仅支持 TinyCD。请人工复核所选后端的初始掩膜。")
                return
            evidence = yield "review_flip_evidence", dict(**pair, out=str(self.directory/uuid4().hex))
            review = yield "review_candidates", dict(**args, probability=evidence["probability"],
                peer={"path":evidence["peer"],"foreground":1}, disposition="pending",
                reason="同模型翻转证据仍需独立人工复核。")
        self.facts["review_decision"] = review["decision"]
        self.facts["selected_mask"] = selected
        metrics = ["pixels", "regions"]
        source = dict(mask=selected, scheme="tinycd", fully_valid=True, decision=review["decision"])
        if partial:
            source.update(fully_valid=False, valid_mask=partial["mask"]["path"])
        if self.contract.get("area_requested"):
            metrics.append("area_m2")
            if pixel_area is not None:
                source["pixel_area_m2"] = pixel_area
                self.facts["pixel_scale"] = dict(pixel_area_m2=pixel_area, reference=reference,
                                                source=scale_source)
        files = yield "stats_report", dict(request=dict(questions={"building":metrics}, inputs={"building":source}))
        self.facts["report_files"] = files
        results = json.loads(Path(files["json"]).read_text(encoding="utf-8"))
        row = results["building"]
        decision = json.loads(Path(review["decision"]).read_text(encoding="utf-8"))
        if row.get("review_decision") != decision or Path(row["mask"]) != Path(selected):
            raise ValueError("报告与本轮复核决定或所选 mask 不一致")
        if partial:
            grid_review.verify_partial_statistics(partial, row, decision, review)
        if position and row.get("pixels", {}).get("valid") != position_review.FULL:
            raise ValueError("位置不确定区不得从模块七的全窗统计分母中扣除")
        mask_bytes = Path(selected).read_bytes()
        mask_digest = hashlib.sha256(mask_bytes).hexdigest()
        if mask_digest != decision["selected"]["sha256"]:
            raise ValueError("复核后的 mask 文件指纹已改变")
        if position and mask_digest != position["initial"]["sha256"]:
            raise ValueError("最终掩膜未经相同的位置稳定性核验")
        handoff_dir = self.directory / uuid4().hex
        handoff_dir.mkdir()
        archived = handoff_dir / ("mask" + Path(selected).suffix)
        archived.write_bytes(mask_bytes)
        estimate = self.facts.get("native_grid_estimate")
        raw_reports = None
        if estimate:
            raw_reports = {key: dict(path=files[key], sha256=hashlib.sha256(Path(files[key]).read_bytes()).hexdigest())
                           for key in ("json", "markdown")}
            files = native_grid_review.label_reports(handoff_dir, files, results, estimate)
            self.facts["report_files"] = files
        elif partial:
            raw_reports = {key: dict(path=files[key], sha256=digest(files[key])) for key in ("json", "markdown")}
            files = grid_review.label_partial_reports(handoff_dir, files, results, partial)
            self.facts["report_files"] = files
        handoff = dict(detector=backend, label_scheme=row["scheme"], mask=archived.name, mask_sha256=mask_digest,
                       reviewed_source=selected, decision=review["decision"], reports={
                           key: dict(path=files[key], sha256=hashlib.sha256(Path(files[key]).read_bytes()).hexdigest())
                           for key in ("json", "markdown")})
        if raw_reports:
            handoff["module7_reports"] = raw_reports
        assessment = self.facts.get("quality_assessment")
        if assessment is not None:
            handoff["quality_assessment"] = assessment
        handoff_path = handoff_dir / "handoff.json"
        self.facts["handoff_draft"] = dict(path=str(handoff_path), manifest=handoff)
        if row["review_decision"]["disposition"] == "pending":
            self.stop("已记录本轮补证结果，统计文件标记为待人工复核。")
        else:
            self.outcome = "partially_delivered" if partial and not partial["fully_valid"] else "delivered"
            self.summary = (f"复核后的预测掩膜中，建筑变化 {row['pixels']['changed']} / {row['pixels']['valid']} 像素，"
                            f"占 {row['pixels']['share']:.2%}，共 {row['regions']['count']} 片。")
            if partial:
                self.summary += "\n" + grid_review.partial_description(partial)
        if row.get("interpretation"):
            self.summary += "\n" + row["interpretation"]
        if "area_m2" in row:
            area = row["area_m2"]
            self.summary += (f"\n变化面积为 {area['value']:g} 平方米，每像元 {area['pixel_area']:g} 平方米。"
                             if area["status"] == "ok" else "\n缺少可靠的像元尺度，无法换算平方米。")
        if estimate:
            self.summary += f"\n影像几何检查：{aligned['status']}。刊发来源及质量证据见交付清单。"
            if position:
                self.summary += ("\n" + position_review.description(position) + "\n位置不确定区 "
                                 + str(handoff_dir / "uncertainty.png"))
        else:
            self.summary += f"\n对齐检查：{aligned['status']}。依据：{aligned.get('method', 'alignment_inspect')}。"
        if self.facts.get("relative_gradient_evidence"):
            support = self.facts["relative_gradient_evidence"]
            self.summary += f" 两期相对梯度有差异，{support['supporting_cells']}/16 个子区的对比度归一化梯度支持继续。"
        if self.facts.get("input_clarity", {}).get("accepted"):
            if self.facts["input_clarity"].get("basis") == "pinned_native_product_clarity_reference":
                self.summary += " 原始梯度告警已保留。告警时相的清晰度落在原生影像实测参考范围内，已核对可信来源及原像素。"
            else:
                self.summary += " 原始梯度告警已保留。独立清晰度检查在告警时相的四个分区测得可用细节。"
        if self.outcome in {"delivered", "partially_delivered"}:
            self.summary += self.quality_note(stopped=False)
        self.summary += f"\n实际检测后端：{backend}。统计报告的 tinycd 字段表示 0/1 标签编码。"
        if self.facts.get("view_review"):
            evidence = self.facts["view_review"]
            self.summary += (f"\n保留初始前景，补入三个翻转视图一致支持的 {evidence['selection']['added']} 个像素。"
                             f"共有 {evidence['disagreement_pixels']} 个像素的视图输出不一致，位置见交付清单。")
        overlap = self.facts.get("overlap_review")
        if overlap and overlap["decision"] == "selected_candidate":
            self.summary += f"\n同权重原生重叠窗复核新增 {overlap['added']}、移除 {overlap['removed']} 个预测像素。"
        self.summary += f"\nMarkdown: {files['markdown']}\nJSON: {files['json']}\n检测来源与掩膜归档：{handoff_path}"
