"""Recognise a well-observed, uniformly small translation at the strict identity threshold.

This is a reason to investigate. It cannot change the raw M3 status, authorize an
estimate, dismiss contradictory landmarks or justify an unverified warp.
"""
from __future__ import annotations

from math import hypot, isfinite
from .m3_policy import GRID_POLICY


def _point(p):
    if all(type(p.get(k)) in (int,float) and isfinite(p[k]) for k in ("dx", "dy", "response")):
        return p["dx"], p["dy"]
    raise ValueError("incomplete_phase_measurement")


def _uniform(initial):
    phase, rigid = initial["phase"], initial["rigid"]
    if (initial["status"] not in ("refused", "misaligned", "unknown")
            or any(v.get("implementation") != "scene_m3_structure_3" for v in (phase, rigid))
            or (rigid["status"], rigid["reason"]) not in (
                ("unknown", "identity_tolerance_exceeded"), ("misaligned", "distributed_rigid_displacement"))
            or phase["status"] not in ("unknown", "misaligned", "refused", "aligned")
            or phase.get("proposal", {}).get("reason") == "ambiguous_periodic_pattern"
            or any(v.get("local_motion_check", {}).get("small_windows") for v in (phase, rigid))
            or rigid.get("estimate_grid", {}).get("periodic")
            or rigid.get("estimate_grid", {}).get("local_motion")):
        return None
    anchors = rigid["anchors"]
    n = len(anchors)
    def finite(v):
        return type(v) in (int, float) and isfinite(v)
    if (not 6 <= n <= 1024 or rigid["quadrants"] != 4 or rigid["inliers"] != n
            or len(rigid["residuals"]) != n or len(rigid["hulls"]) != 2
            or not all(finite(v) and 0 <= v <= 1 for v in rigid["residuals"])
            or not all(finite(v) and .25 <= v <= 1 for v in rigid["hulls"])
            or not finite(rigid["rotation_degrees"]) or abs(rigid["rotation_degrees"]) > .15
            or len(rigid["corner_displacements"]) != 4
            or not all(finite(v) and .4 <= v <= 2.5 for v in rigid["corner_displacements"])):
        return None
    global_phase = phase["global_phase"]
    gx, gy = _point(global_phase)
    if global_phase["response"] < .40 or not .4 <= hypot(gx,gy) <= 2.5:
        return None
    proposal = phase.get("proposal", {})
    if proposal.get("eligible") is True or "sampling_offset" in proposal:
        dx, dy = proposal["sampling_offset"]
        if not (finite(dx) and finite(dy) and hypot(dx,dy) <= 3 and hypot(dx-gx,dy-gy) <= 1.25):
            return None
    for p in rigid.get("corner_check", {}).get("anchors", []):
        if not (finite(p["dx"]) and finite(p["dy"]) and hypot(p["dx"],p["dy"]) <= 3
                and hypot(p["dx"]-gx,p["dy"]-gy) <= 1.5):
            return None
    sites, lengths, quadrants = set(), [], set()
    for p in anchors:
        if (not all(finite(p[k]) for k in ("dx","dy","x","y","ncc","roundtrip"))
                or not (0 <= p["x"] < 256 and 0 <= p["y"] < 256 and 0 <= p["roundtrip"] <= 1.01
                        and .3 <= p["ncc"] <= 1.001)
                or hypot(p["dx"]-gx,p["dy"]-gy)>1.25):
            return None
        sites.add((p["x"],p["y"]))
        quadrants.add((p["x"]>=128,p["y"]>=128))
        lengths.append(hypot(p["dx"],p["dy"]))
    if len(sites)!=n or len(quadrants)!=4 or max(lengths)>3:
        return None
    tiles = set()
    for p in phase["tiles"]:
        dx,dy = _point(p)
        if p["response"] < .45:
            continue
        if hypot(dx,dy)>3 or hypot(dx-gx,dy-gy)>1.5:
            return None
        tiles.add((p["x"]>=128,p["y"]>=128))
    if len(tiles)<3:
        return None
    return dict(policy=GRID_POLICY, level="coherent_small_shift", action="request_evidence",
                grid_reason="distributed_small_translation", observations=n,
                max_observed_px=max(lengths), grid_matches=0, grid_max_px=None)


def small_shift(initial):
    try:
        return _uniform(initial)
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
        return None
