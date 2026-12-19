"""Trusted M3 evidence adapters. Keep raw paths, IDs and receipts out of planner state."""
from __future__ import annotations

from math import hypot, isfinite

from .m3_policy import ESTIMATE_LIMIT, GRID_POLICY


def eligibility(grade):
    """Only bounded v2 findings or a separately corroborated near-threshold translation can enter."""
    if grade.get("policy") != GRID_POLICY:
        return None
    key = grade.get("level"), grade.get("action"), grade.get("grid_reason")
    if key == ("coherent_small_shift", "request_evidence", "distributed_small_translation"):
        return "small_shift"
    if key in (("small_motion", "estimate", "original_support"),
               ("grid_support", "estimate", "separated_matches")):
        return "supported"
    if key in (("unresolved", "request_evidence", "insufficient_grid_support"),
               ("limited_evidence", "request_evidence", "insufficient_grid_support")):
        return "weak"
    return None


def _number(v, low, high, integer=False):
    if (type(v) not in (int, float) or not isfinite(v) or not low <= v <= high
            or (integer and type(v) is not int)):
        raise ValueError("invalid_m3_observation")
    return v


def summarize(grade, profile, quality):
    kind = eligibility(grade)
    if not kind or quality not in ("normal", "risk"):
        raise ValueError("ineligible_m3_measurement")
    if any(type(profile[k]) is not int or profile[k] != v
           for k, v in (("width", 256), ("height", 256), ("channels", 3))):
        raise ValueError("invalid_m3_size")
    def side(values):
        return {k: _number(values[k], 0, high) for k, high in (
            ("luminance", 255), ("contrast", 255), ("entropy", 8), ("detail", 255), ("clipped", 1))}
    image = dict(width=256, height=256, channels=3, before=side(profile["before"]),
                 after=side(profile["after"]), exposure_gap=_number(profile["exposure_gap"], 0, 255),
                 detail_ratio=_number(profile["detail_ratio"], 0, 1),
                 median_similarity=_number(profile["median_similarity"], -1, 1),
                 matching_blocks=_number(profile["matching_blocks"], 0, 16, True),
                 matching_quadrants=_number(profile["matching_quadrants"], 0, 4, True))
    n = _number(grade["observations"], 0, 1024, True)
    count = _number(grade["grid_matches"], 0, 50, True)
    if (n == 0) != (grade.get("max_observed_px") is None) or (count == 0) != (grade["grid_max_px"] is None):
        raise ValueError("inconsistent_m3_counts")
    if ((kind == "supported" and n < 2) or (kind == "weak" and n > 1)
            or (kind == "small_shift" and (n < 6 or count))):
        raise ValueError("inconsistent_m3_grade")
    return dict(profile=image, quality=quality, support=kind,
                measurements=dict(observations=n, grid_matches=count,
                    max_observed_px=round(_number(grade["max_observed_px"], 0, ESTIMATE_LIMIT), 4) if n else None,
                    grid_max_px=round(_number(grade["grid_max_px"], 0, 17), 4) if count else None))


def _matches(raw, sites):
    a = {key: _number(raw[key], 0, sites, True) for key in
         ("small", "far", "strong_far", "far_consensus", "quadrants", "stationary", "distinct")}
    a["strongest"] = _number(raw["strongest"], 0, 1.0001)
    if (a["small"] + a["far"] > sites or a["strong_far"] > a["far"]
            or a["far_consensus"] > max(0, a["far"]-1)
            or not (min(1, a["small"]) <= a["quadrants"] <= min(a["small"], 4))
            or max(a["stationary"], a["distinct"]) > a["small"]
            or (a["small"] == 0) != (a["strongest"] == 0)):
        raise ValueError("invalid_m3_patch_counts")
    return a


def _peak(v):
    return dict(dx=_number(v["dx"], -12, 12, True), dy=_number(v["dy"], -12, 12, True),
                peak=_number(v["peak"], -1.001, 1.001), strength=_number(v["strength"], 0, 21000),
                gap=_number(v["gap"], 0, 2.001))


def evidence(raw, mode):
    from algorithms.registration.m3_screen import METHOD
    if (raw.get("method") != METHOD or raw.get("mode") != mode or mode not in ("local", "context")
            or (raw["surroundings"] is None) != (mode == "local")):
        raise ValueError("invalid_m3_probe")
    q = raw["votes"]["quadrants"]
    if not isinstance(q, list) or len(q) != 4:
        raise ValueError("invalid_m3_quadrants")
    return dict(mode=mode, target=_matches(raw["target"], 25),
                surroundings=_matches(raw["surroundings"], 32) if mode == "context" else None,
                whole=_peak(raw["votes"]["whole"]), quadrants=[_peak(v) for v in q])


def _near(v):
    return hypot(v["dx"], v["dy"]) <= ESTIMATE_LIMIT


def _clear(v):
    return v["peak"] >= .055 and v["strength"] >= 3 and v["gap"] >= .007


def replicated(info):
    """A pooled peak and a single weak quadrant are not two independent measurements."""
    t = info["target"]
    # A few coincident structures must not outweigh both the pooled displacement
    # and at least as many distant as nearby reciprocal sites.
    if not _near(info["whole"]) and t["far"] >= t["small"]:
        return False
    return (t["quadrants"] >= 2 or (t["distinct"] > 0 and t["small"] >= t["far"])
            or sum(_near(v) and _clear(v) for v in info["quadrants"]) >= 2)


def assess(info):
    """Limit what can be shown for review. A weak signal can never authorize publication."""
    t, ring, joint = info["target"], info["surroundings"], info["whole"]
    far = [v for v in info["quadrants"] if _clear(v) and not _near(v)]
    if (t["strong_far"] or t["far_consensus"] or (not _near(joint) and _clear(joint))
            or any(v["peak"] >= .22 and v["strength"] >= 4 for v in far)
            or any(hypot(v["dx"]-w["dx"], v["dy"]-w["dy"]) <= 1.5
                   for i, v in enumerate(far) for w in far[:i])):
        return "displaced"
    if ring and (ring["far_consensus"] or ring["strong_far"]):
        return "context_conflict"
    near = sum(_near(v) and _clear(v) for v in info["quadrants"])
    # A pair of reciprocal sites, or a joint response confirmed elsewhere in the target.
    spread = t["small"] >= 2 and t["quadrants"] >= 2 and t["distinct"] > 0
    central = (_near(joint) and joint["peak"] >= .06 and joint["strength"] >= 2.7
               and (near or t["distinct"] or (t["small"] >= 2 and _clear(joint))))
    if spread or (central and (hypot(joint["dx"], joint["dy"]) <= 2.5 or near >= 2)):
        return "corroborated"
    if (ring and ring["small"] >= 3 and ring["quadrants"] >= 2 and ring["distinct"] >= 1
            and _near(joint) and joint["peak"] >= .05 and (t["small"] or near)):
        return "context_supported"
    return "inconclusive"
