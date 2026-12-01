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
