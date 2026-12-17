"""Combine existing quality measurements and independently requested geometric evidence."""
import hashlib
import math
from pathlib import Path
from statistics import median


RELATIVE_FLAGS = {"pair.before_has_lower_gradient_metrics", "pair.after_has_lower_gradient_metrics"}
RECHECK_REASONS = {"weak_or_ambiguous_phase_peak", "insufficient_post_alignment_similarity",
                   "small_estimate_but_insufficient_similarity", "insufficient_internal_correlation_gain"}

QUALITY_LABELS = {
    "low_texture_or_constant": "纹理不足或近似常量",
    "low_mean_brightness": "平均亮度偏低",
    "high_mean_brightness": "平均亮度偏高",
    "many_zero_channels": "零值通道占比过高",
    "many_255_channels": "满值通道占比过高",
    "low_laplacian_variance_screening": "拉普拉斯方差偏低",
    "low_tenengrad_energy_screening": "Tenengrad 梯度能量偏低",
    "before_has_lower_gradient_metrics": "梯度指标低于 T2",
    "after_has_lower_gradient_metrics": "梯度指标低于 T1",
    "insufficient_texture_for_sharpness_interpretation": "纹理不足，梯度难以解释为清晰度",
}
UNUSABLE_DETAIL = {"low_texture_or_constant", "many_zero_channels", "many_255_channels"}


def quality_observation(quality, support=None, clarity=None):
    warnings = []
    for flag in quality.get("heuristic_flags", []):
        side, _, signal = flag.partition(".")
        if side == "before" or flag == "pair.before_has_lower_gradient_metrics":
            phases = ["T1"]
        elif side == "after" or flag == "pair.after_has_lower_gradient_metrics":
            phases = ["T2"]
        else:
            phases = ["T1", "T2"]
        warnings.append(dict(code=flag, phases=phases, label=QUALITY_LABELS.get(signal, flag),
                             category="insufficient_detail_or_clipping" if signal in UNUSABLE_DETAIL
                             else "quality_warning"))
    method = None
    if support:
        method = support.get("basis") or support.get("method") or "contrast_normalized_gradient"
    observation = dict(profile=quality.get("config_version"), warnings=warnings,
                       status="supported" if support else "unresolved" if warnings else "clear",
                       corroboration=dict(status="supported" if support else "insufficient" if clarity
                                          else "not_used", method=method or (clarity or {}).get("method")))
    images = quality.get("images", {})
    observation["measurements"] = {
        phase: {key: images[side][key] for key in ("brightness", "sharpness", "clipping")
                if key in images[side]}
        for side, phase in (("before", "T1"), ("after", "T2")) if side in images
    }
    if support and "supporting_cells" in support:
        observation["corroboration"].update(supporting_cells=support["supporting_cells"],
                                             total_cells=support["total_cells"])
    return observation


def describe_quality(observation, title):
    warnings = observation["warnings"]
    if not warnings:
        return f"{title}未触发质量告警。"
    findings = "、".join(f"{'/'.join(w['phases'])} {w['label']}" for w in warnings)
    proof = observation["corroboration"]
    if "supporting_cells" in proof:
        support = f"{proof['supporting_cells']}/{proof['total_cells']} 个分块的归一化梯度提供佐证。"
    elif proof["method"] == "pinned_native_product_clarity_reference":
        support = "已取得可信刊发影像的清晰度参考佐证，保留原告警。"
    elif proof["status"] == "supported":
        support = "已取得独立清晰度佐证，保留原告警。"
    elif proof["status"] == "insufficient":
        support = "独立清晰度证据不足。"
    else:
        support = "未取得可用于继续处理的质量佐证。"
    return f"{title}发现 {findings}。{support}"


def gradient_evidence(quality):
    """Corroborate a relative-gradient clue with absolute and contrast-normalized tile measurements."""
    flags = quality.get("heuristic_flags", [])
    if len(flags) != 1 or flags[0] not in RELATIVE_FLAGS:
        return None
    try:
        sides = [quality["images"][key] for key in ("before", "after")]
        if any(side["heuristic_flags"] or side["texture_assessment"] != "measurable"
               or not side["validation"]["valid"] or len(side["tiles"]) != 16 for side in sides):
            return None
        # A pure gain rescales variance and both gradient powers by the same factor.
        # Blur can depress normalized gradient power even when an absolute threshold passes.
        lower = 0 if flags[0] == "pair.before_has_lower_gradient_metrics" else 1
        ratios = []
        for a, b in zip(sides[lower]["tiles"], sides[1-lower]["tiles"]):
            if (a["bbox"] != b["bbox"] or a["texture_assessment"] != "measurable"
                    or b["texture_assessment"] != "measurable"):
                return None
            if a["heuristic_flags"] or b["heuristic_flags"]:
                continue
            relative = [(a["sharpness"][k] / a["brightness"]["variance"]) /
                        (b["sharpness"][k] / b["brightness"]["variance"])
                        for k in ("laplacian_variance", "tenengrad_energy")]
            if all(math.isfinite(v) and v >= .50 for v in relative):
                ratios.append(relative)
        if len(ratios) < 12:
            return None
        return dict(flags=flags, supporting_cells=len(ratios), total_cells=16,
                    median_normalized_ratios=[median(column) for column in zip(*ratios)],
                    quality_profile=quality["config_version"], requires_verified_alignment=True)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None


def gradient_warning_sides(flags):
    """Identify the affected phases when every warning concerns gradients alone."""
    sides = set()
    for flag in flags:
        if flag in RELATIVE_FLAGS:
            sides.add("before" if ".before_" in flag else "after")
            continue
        side, _, measure = flag.partition(".")
        if side not in {"before", "after"} or measure not in {
            "low_laplacian_variance_screening", "low_tenengrad_energy_screening"
        }:
            return set()
        sides.add(side)
    return sides


def corroborate_quality(pair, quality, contract, facts):
    previous = gradient_evidence(quality)
    if facts.get("tile"):
        facts["quality_assessment"] = quality_observation(quality, previous)
    if previous is not None or not contract.get("clarity_available"):
        return previous
    flags = quality.get("heuristic_flags", [])
    sides = gradient_warning_sides(flags)
    if not sides:
        return None
    evidence = yield "clarity_inspect", pair
    try:
        if evidence["method"] != "crete_blur_effect_11" or evidence["threshold"] != .35 or evidence["minimum_span"] != 16:
            raise ValueError("unexpected clarity measurement")
        for side, path in pair.items():
            image = evidence["images"][side]
            if image["path"] != path or image["sha256"] != hashlib.sha256(Path(path).read_bytes()).hexdigest():
                raise ValueError("clarity observation belongs to a different image")
        accepted = all(_supports_detail(evidence["images"][side]) for side in sides)
    except (OSError, ValueError, KeyError, TypeError):
        accepted = False
    proof = dict(method="crete_blur_effect_11", flags=flags, phases=sorted(sides), accepted=accepted,
                 observation=evidence, requires_verified_geometry=True)
    facts["input_clarity"] = proof
    if facts.get("tile"):
        facts["quality_assessment"] = quality_observation(quality, proof if accepted else None, proof)
    return proof if accepted else None


def _supports_detail(image):
    quadrants = image["quadrants"]
    return (image["supports_native_detail"] is True and image["p01_p99_span"] >= 16
            and len(quadrants) == 4
            and {(q["x"], q["y"]) for q in quadrants} == {(0, 0), (128, 0), (0, 128), (128, 128)}
            and all(isinstance(q["blur"], (float, int)) and 0 <= q["blur"] < .35 for q in quadrants))


def fits_native_clarity(proof):
    """Apply reference limits calibrated on original optical products. Caller checks provenance."""
    try:
        sides = gradient_warning_sides(proof["flags"])
        if not sides or proof["method"] != "crete_blur_effect_11" or set(proof["phases"]) != sides:
            return False
        original = proof["observation"]
        if (original["method"] != "crete_blur_effect_11" or original["threshold"] != .35
                or original["minimum_span"] != 16):
            return False
        images = original["images"]
        for side in sides:
            image = images[side]
            cells = image["quadrants"]
            span = image["p01_p99_span"]
            if (not 16 <= span <= 255 or not 0 <= image["global_blur"] <= 1 or len(cells) != 4
                    or {(q["x"], q["y"]) for q in cells} != {(0, 0), (128, 0), (0, 128), (128, 128)}
                    or not all(0 <= q["blur"] <= 1 for q in cells)):
                return False
            worst = max(q["blur"] for q in cells)
            # Low-contrast 8-bit images can create quantization contours under severe blur.
            # Calibration uses the observed span of the image, never its dataset or filename.
            bands = [(128, .45), (64, .50), (32, .375), (16, .35)]
            strict_limit = next(limit for minimum, limit in bands if span >= minimum)
            in_reference = image["global_blur"] <= .35956424830885775 and worst <= .4096424332260407
            if not in_reference and worst >= strict_limit:
                return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def rigid_identity(proof, inputs):
    """Check a bound, distributed independent identity receipt at the one-pixel limit."""
    if (not isinstance(proof, dict) or proof.get("method") != "opencv_reciprocal_template_v1"
            or proof.get("inputs") != inputs or proof.get("status") != "aligned"
            or proof.get("reason") != "distributed_identity_within_one_pixel"):
        return False
    motion = proof.get("local_motion_check")
    if (not isinstance(motion, dict) or motion.get("method") != "reciprocal_local_motion_v1"
            or motion.get("status") != "no_verified_displacement"):
        return False

    def bounded(metric, count):
        values = proof.get(metric)
        return (isinstance(values, list) and len(values) == count
                and all(type(value) in (int, float) and 0 <= value <= 1 for value in values))

    anchors = proof.get("anchors")
    return (isinstance(anchors, list) and len(anchors) >= 6 and proof.get("inliers") == len(anchors)
            and proof.get("quadrants") == 4 and type(proof.get("hull_fraction")) in (int, float)
            and .25 <= proof["hull_fraction"] <= 1 and bounded("residuals", len(anchors))
            and bounded("corner_displacements", 4))


def resolve_alignment(pair, original, contract, *, require_rigid=False):
    """Yield a read-only landmark check when the contract or image evidence requires it."""
    result = dict(original, original_status=original["status"], method=original.get("method", "alignment_inspect"))
    local = original.get("local_motion_check") or {}
    if (contract.get("alignment_tool") and original["status"] in {"aligned", "unknown"}
            and (contract["alignment_tool"] == "alignment_inspect" or
                 local.get("method") != "reciprocal_local_motion_v1" or
                 local.get("status") not in {"no_verified_displacement", "conflict"})):
        return dict(result, status="unknown", reason="local_motion_evidence_unavailable")
    if local.get("status") == "conflict":
        return dict(result, status="unknown", reason="conflicting_local_displacement")
    recheck = original["status"] == "unknown" and original.get("reason") in RECHECK_REASONS
    if not contract.get("rigid_verifier_available") or not (recheck or (require_rigid and original["status"] == "aligned")):
        return result
    support = yield "alignment_verify_rigid", pair
    result["independent_evidence"] = support
    if (not isinstance(support, dict) or support.get("method") != "opencv_reciprocal_template_v1"
            or support.get("status") not in {"aligned", "misaligned"} or not isinstance(support.get("inputs"), dict)):
        return result
    for key, name in pair.items():
        path = Path(name)
        entry = support.get("inputs", {}).get(key, {})
        if (not isinstance(entry, dict) or entry.get("path") != str(path) or not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != entry.get("sha256")):
            return result
    return dict(result, status=support["status"], method=support["method"], reason=support["reason"])
