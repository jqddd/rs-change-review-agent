"""Combine existing quality measurements and independently requested geometric evidence."""
import hashlib
import math
from pathlib import Path
from statistics import median


RELATIVE_FLAGS = {"pair.before_has_lower_gradient_metrics", "pair.after_has_lower_gradient_metrics"}
RECHECK_REASONS = {"weak_or_ambiguous_phase_peak", "insufficient_post_alignment_similarity",
                   "small_estimate_but_insufficient_similarity", "insufficient_internal_correlation_gain"}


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


def resolve_alignment(pair, original, contract):
    """Yield a read-only landmark check only for unresolved image similarity."""
    result = dict(original, original_status=original["status"], method=original.get("method", "alignment_inspect"))
    local = original.get("local_motion_check") or {}
    if (contract.get("alignment_tool") and original["status"] in {"aligned", "unknown"}
            and (contract["alignment_tool"] == "alignment_inspect" or
                 local.get("method") != "reciprocal_local_motion_v1" or
                 local.get("status") not in {"no_verified_displacement", "conflict"})):
        return dict(result, status="unknown", reason="local_motion_evidence_unavailable")
    if local.get("status") == "conflict":
        return dict(result, status="unknown", reason="conflicting_local_displacement")
    if (original["status"] != "unknown" or original.get("reason") not in RECHECK_REASONS
            or not contract.get("rigid_verifier_available")):
        return result
    support = yield "alignment_verify_rigid", pair
    result["independent_evidence"] = support
    if support.get("method") != "opencv_reciprocal_template_v1" or support.get("status") not in {"aligned", "misaligned"}:
        return result
    for key, name in pair.items():
        path = Path(name)
        entry = support.get("inputs", {}).get(key, {})
        if (entry.get("path") != str(path) or not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != entry.get("sha256")):
            return result
    return dict(result, status=support["status"], method=support["method"], reason=support["reason"])
