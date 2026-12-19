"""Opt-in M3 planning for the ambiguous branch of the trusted Scene C host."""
from __future__ import annotations

from copy import deepcopy
import re

from .m3_facts import assess, eligibility, evidence, replicated, summarize

POLICY = "adaptive_v3"
PROBES = ("probe_local", "probe_context")
REASONS = frozenset({"low_texture", "quality_risk", "check_motion", "need_context", "insufficient",
                     "user_priority", "support_present", "conflicting", "budget"})
_PRIORITIES = ("balanced", "speed", "careful")
_STRICT = re.compile(r"严格|只接受.*核验|仅限.*核验|只要.*确[认定]|必须.*(?:配准|核验)|"
                     r"(?:不|禁止|无需|拒绝|别|勿)(?:再|要|做|允许|接受|能|用|出|给|进行|输出|提供|任何|看|可)*"
                     r"(?:初筛|估[计测算]|试[跑算]|候选|推理|检测)|"
                     r"\bstrict\b|verified only|(?:no|without) (?:estimate|preview|candidate)", re.I)
_PRIVATE = re.compile(r"仅供|仅做|仅限|只做|仅作|只看|初筛|候选|不(?:得|要|可|能|允许)?(?:公开|发布|交付|出报告)|"
                      r"private|preview|screening|do not publish|review only", re.I)


def private_only(question):
    """A request for an internal preview also limits a fully verified result."""
    return bool(re.search(r"禁止发布|禁止公开|不(?:得|要|可|能|允许)?(?:公开|发布|交付|出报告)|"
                          r"只供内部|仅供内部|只做初筛|仅做初筛|仅内部|do not publish|review only|private only",
                          question, re.I))


def goal(intent, question="", settings=None):
    """Structured permissions are upper bounds. Natural language can only narrow them."""
    if settings is None:
        settings = {}
    if (type(settings) is not dict or set(settings)-{"priority", "max_probes", "publish_estimate"}
            or not isinstance(question, str) or len(question) > 800
            or intent not in ("strict", "estimate_allowed")):
        raise ValueError("invalid_m3_goal")
    q = question.strip()
    budget = settings.get("max_probes", 2)
    publish = settings.get("publish_estimate", False)
    priority = settings.get("priority", "balanced")
    if (type(budget) is not int or not 0 <= budget <= 2 or type(publish) is not bool
            or priority not in _PRIORITIES):
        raise ValueError("invalid_m3_goal")
    if re.search("谨慎|精度|准确|稳妥|减少误报|交叉|仔细|保守|careful|precision", q, re.I):
        priority = "careful"
    elif priority == "balanced" and re.search("尽快|快速|优先速度|节省|加急|quick|fast", q, re.I):
        priority = "speed"
    if re.search("不(?:要|再|允许|用)?(?:补测|额外|追加)|禁止补测|no extra", q, re.I):
        budget = 0
    if re.search("最多一|至多一|只补测一|最多1次|至多1次|only one", q, re.I):
        budget = min(budget, 1)
    strict = intent == "strict" or bool(_STRICT.search(q))
    return dict(question=q, strict=strict, priority=priority, max_probes=budget,
                publish_estimate=publish and not strict and not _PRIVATE.search(q) and not private_only(q))


def _local(state):
    """Deterministic, offline comparator. Do not attribute this branch to an LLM."""
    choices = state["allowed"]
    user = state["user"]
    cautious = user["priority"] == "careful"
    image = state["profile"]
    low = min(image[s]["detail"] for s in ("before", "after")) < 8 or image["matching_quadrants"] < 2
    risk = (state["quality"] == "risk" or image["exposure_gap"] >= 35
            or image["detail_ratio"] < .55 or (state["measurements"]["grid_max_px"] or 0) > 3)
    checked = state["extra"] is not None
    supported = state["support"] == "supported"
    if "try_repair" in choices and (cautious or re.search(r"校正|纠偏|配准|修正|repair", user["question"], re.I)):
        return "try_repair", "user_priority"
    # Avoid re-testing every already-supported preliminary screen because of one weak
    # grid outlier. Use a second check for estimates, careful work or very different detail.
    need_check = (risk and user["publish_estimate"]) or (low and image["detail_ratio"] < .55)
    if not checked and (not supported or cautious or (need_check and user["priority"] != "speed")):
        if "probe_context" in choices and (low or cautious or risk) and user["priority"] != "speed":
            return "probe_context", "low_texture" if low else "need_context"
        if "probe_local" in choices:
            return "probe_local", "quality_risk" if risk else "check_motion"
    if cautious and state["finding"] not in ("corroborated", "context_supported"):
        if "probe_context" in choices:
            return "probe_context", "need_context"
        return "manual_review", "insufficient"
    if "estimate" in choices:
        return "estimate", "support_present"
    if "detect_candidate" in choices:
        return "detect_candidate", "support_present"
    if "probe_context" in choices:
        return "probe_context", "need_context"
    return "manual_review", "insufficient"


def abstain(reason, planner="guard"):
    return dict(policy=POLICY, planner=planner, steps=[], action="manual_review", reason=reason)


async def plan(*, user, grade, profile, quality, context, probe, planner=None, repairable=False):
    """Choose bounded actions. Caller has already checked source, target, M2 and initial geometry."""
    if user["strict"] or eligibility(grade) is None:
        return abstain("strict_only" if user["strict"] else "ineligible_geometry")
    fields = summarize(grade, profile, quality)
    supported = fields["support"] == "supported"
    name = "local_rules" if planner is None else ("deepseek" if getattr(planner, "provider", "") == "deepseek"
                                                   else "injected")
    result = abstain("insufficient", name)
    result.update(user=deepcopy(user), **fields)
    extra, finding, count = None, "unmeasured", 0
    while True:
        if finding in ("displaced", "context_conflict"):
            result["reason"] = finding
            return result
        remaining = user["max_probes"] - count
        choices = ["manual_review"]
        if (fields["support"] == "small_shift" and repairable is True and remaining
                and not re.search(r"禁止|保持原图|不(?:要|能|允许)?(?:配准|修正|校正|重采样)|do not warp",
                                  user["question"], re.I)):
            choices.append("try_repair")
        if remaining and extra is None:
            choices.append("probe_local")
        if remaining and context and (extra is None or extra["mode"] == "local"):
            choices.append("probe_context")
        # M5 private screening may be broader than reportable estimates.
        confirmed = finding in ("corroborated", "context_supported")
        if supported or confirmed:
            choices.append("detect_candidate")
        if (supported and user["publish_estimate"] and (not extra or confirmed)
                and (user["priority"] != "careful" or confirmed)
                and ((fields["measurements"]["grid_max_px"] or 0) <= 3 or confirmed)):
            choices.append("estimate")
        if len(choices) == 1:
            result["reason"] = "insufficient" if extra else "budget"
            return result
        state = dict(**fields, user=user, remaining=remaining, allowed=choices, extra=extra, finding=finding)
        step = dict(allowed=choices, remaining=remaining, finding=finding)
        result["steps"].append(step)
        if planner is None:
            action, reason = _local(state)
        else:
            try:
                answer = await planner(deepcopy(state))
                if (not isinstance(answer, dict) or set(answer) != {"action", "reason"}
                        or type(answer["action"]) is not str or type(answer["reason"]) is not str):
                    raise ValueError("invalid_m3_choice")
                action, reason = answer["action"], answer["reason"]
            except Exception:
                step["error"] = result["reason"] = "planner_failed"
                return result
        if action not in choices or reason not in REASONS:
            step["error"] = result["reason"] = "unauthorized_choice"
            return result
        step.update(action=action, reason=reason)
        if action not in PROBES:
            result.update(action=action, reason=reason)
            return result
        mode = action.removeprefix("probe_")
        count += 1
        try:
            measured = evidence(await probe(mode), mode)
            if extra and any(extra[k] != measured[k] for k in ("target", "whole", "quadrants")):
                raise ValueError("changed_target_evidence")
            extra = measured
            finding = assess(extra)
            if (fields["support"] == "weak" and finding in ("corroborated", "context_supported")
                    and not replicated(extra)):
                finding = "inconclusive"
            step.update(evidence=extra, result=finding)
        except Exception:
            step["error"] = result["reason"] = "probe_failed"
            return result
