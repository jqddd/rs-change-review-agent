"""Risk routing after Scene C geometry measurement. This never certifies alignment.

Consume only a bound M3 receipt, explicit host permissions and verified input
conditions. No model scores, truth, file names, domains or user prompts.
"""

from math import hypot, isfinite

POLICY = "graded_v1"
GRID_POLICY = "graded_v2"
GRID_SUPPORT_LIMIT = 2.0
# Screening limit for *estimates* on RGB256 inputs, not a geometric tolerance.
ESTIMATE_LIMIT = 3.0
LEVELS = frozenset(
    {
        "verified",
        "verified_repair",
        "small_motion",
        "grid_support",
        "limited_evidence",
        "unresolved",
        "local_conflict",
        "motion_risk",
        "misaligned",
        "source_mismatch",
        "input_blocked",
        "repair_failed",
    }
)
ACTIONS = frozenset(
    {
        "detect",
        "detect_repaired",
        "estimate",
        "request_permission",
        "request_evidence",
        "review_region",
        "request_border",
        "request_repair",
        "stop",
    }
)


def _finite(value):
    return type(value) in (float, int) and isfinite(value)


def _observations(phase, rigid):
    """Keep the largest credible movement, including a lone displaced corner."""
    votes = list(rigid["anchors"]) + list(rigid.get("corner_check", {}).get("anchors", []))
    m = phase["proposal"].get("reciprocal_detail")
    if m and m["ncc"] >= 0.15 and m["psr"] >= 3 and m["roundtrip"] <= 0.75 and m["prominence"] >= 0.04:
        votes.append(m)
    g = phase["global_phase"]
    if g["response"] >= 0.40:
        votes.append(g)
    if not all(_finite(v[k]) for v in votes for k in ("dx", "dy")):
        raise ValueError("Invalid M3 movement")
    return votes


def _regions(phase, rigid):
    """Indicative review windows only. Bounds are local to the T1 target."""
    boxes = []

    def add(x, y, w):
        if not all(_finite(i) for i in (x, y, w)) or not 0 < w <= 256:
            return
        box = [max(0, min(256 - int(w), int(i))) for i in (x, y)] + [int(w)] * 2
        if box not in boxes:
            boxes.append(box)

    for site in rigid.get("local_motion_check", {}).get("small_windows", []):
        add(site["x"], site["y"], site["size"])
    for p, err in zip(rigid.get("anchors", []), rigid.get("residuals", [])):
        if err > 1:
            add(p["x"] - 32, p["y"] - 32, 64)
    for p in phase.get("tiles", []):
        if p["response"] >= 0.45 and hypot(p["dx"], p["dy"]) > 1.25:
            add(p["x"] - 32, p["y"] - 32, 64)
    return boxes[:8]


def grade_geometry(
    initial,
    *,
    verified,
    repaired,
    repair_reason,
    estimate_allowed,
    source_verified,
    grid_comparable,
    full_support,
    quality_usable,
    policy=POLICY,
):
    """Use after the normal geometry gate. Only narrow an estimate grant."""
    if policy not in (POLICY, GRID_POLICY):
        raise ValueError("Unknown M3 policy")
    if source_verified is not True:
        return dict(policy=policy, level="source_mismatch", action="stop")
    if not all(v is True for v in (grid_comparable, full_support, quality_usable)):
        return dict(policy=policy, level="input_blocked", action="stop")
    grade = measurement_advice(
        initial, verified=verified, repaired=repaired, repair_reason=repair_reason, policy=policy
    )
    if grade["action"] == "request_permission" and estimate_allowed is True:
        grade["action"] = "estimate"
    return grade


def measurement_advice(initial, *, verified, repaired, repair_reason, policy=POLICY):
    """A geometric recommendation alone can never grant permission to estimate."""
    grade = _original_advice(initial, verified=verified, repaired=repaired, repair_reason=repair_reason)
    if policy == POLICY:
        return grade
    if policy != GRID_POLICY:
        raise ValueError("Unknown M3 policy")
    grade["policy"] = GRID_POLICY
    # Never override a conflict, a large original movement or an unsuccessful repair.
    if (
        initial["status"] != "unknown"
        or grade["action"] not in ("request_permission", "request_evidence")
        or "observations" not in grade
    ):
        return grade
    return _grid_advice(initial, grade)


def _original_advice(initial, *, verified, repaired, repair_reason):

    def result(level, action, **extra):
        return dict(
            policy=POLICY,
            level=level,
            action=action,
            reference_grid="T1",
            estimate_limit_px=ESTIMATE_LIMIT,
            **extra,
        )

    state = initial["status"]
    if state == "mismatch":
        return result("source_mismatch", "stop")
    phase, rigid = initial.get("phase", {}), initial.get("rigid", {})
    if state in ("refused", "conflict") or any(
        m.get("local_motion_check", {}).get("status") == "conflict" for m in (phase, rigid)
    ):
        return result("local_conflict", "review_region", target_local_boxes=_regions(phase, rigid))
    if verified is True:
        if repaired is True and state == "misaligned" and repair_reason == "verified_after_translation":
            return result("verified_repair", "detect_repaired", boundary_warning=True)
        if repaired is False and state == "aligned":
            return result("verified", "detect")
        raise ValueError("Inconsistent M3 verified decision")
    if state == "misaligned":
        if repair_reason == "missing_real_border_pixels":
            return result("repair_failed", "request_border")
        if repair_reason in (
            "registration_recheck_failed",
            "repair_quality_or_support_failed",
            "nontranslation_or_inconsistent_motion",
        ):
            return result("repair_failed", "review_region", target_local_boxes=_regions(phase, rigid))
        if (
            repair_reason in (None, "measured_displacement")
            and phase.get("proposal", {}).get("eligible") is True
        ):
            return result("misaligned", "request_repair")
        return result("misaligned", "stop")
    if (
        state != "unknown"
        or repaired is not False
        or verified is not False
        or any(m.get("implementation") != "scene_m3_structure_3" for m in (phase, rigid))
        or phase.get("status") not in ("unknown", "aligned")
        or rigid.get("status") != "unknown"
        or rigid.get("reason")
        not in ("insufficient_reciprocal_landmarks", "insufficient_spatial_coverage")
        or phase.get("proposal", {}).get("reason") == "ambiguous_periodic_pattern"
    ):
        return result("unresolved", "request_evidence")
    votes = _observations(phase, rigid)
    if not votes:
        return result("unresolved", "request_evidence", observations=0)
    largest = max(hypot(p["dx"], p["dy"]) for p in votes)
    info = dict(observations=len(votes), max_observed_px=largest)
    if largest > ESTIMATE_LIMIT:
        return result("motion_risk", "review_region", target_local_boxes=_regions(phase, rigid), **info)
    # A single apparently stationary patch is common even in unrelated pairs.
    # Clustered observations from identical anchor positions count only once.
    if len(votes) < 2:
        return result("limited_evidence", "request_evidence", **info)
    pairs = [
        hypot(a["dx"] - b["dx"], a["dy"] - b["dy"])
        for i, a in enumerate(votes)
        for b in votes[i + 1 :]
        if "x" not in a or "x" not in b or (a["x"], a["y"]) != (b["x"], b["y"])
    ]
    if not pairs or min(pairs) > 1.5 or max(pairs) > 2:
        return result(
            "limited_evidence", "review_region", target_local_boxes=_regions(phase, rigid), **info
        )
    return result("small_motion", "request_permission", **info)


def _grid_advice(initial, grade):
    """Read a pinned verifier receipt. Additional evidence can only support an estimate."""
    grid = initial["rigid"].get("estimate_grid")

    def hold(reason):
        return dict(grade, level="unresolved", action="request_evidence", grid_reason=reason)

    if (
        not isinstance(grid, dict)
        or grid.get("method") != "reciprocal_grid_v2"
        or type(grid.get("periodic")) is not bool
        or not isinstance(grid.get("matches"), list)
        or not isinstance(grid.get("local_motion"), list)
    ):
        return hold("missing_grid")
    if grid["periodic"]:
        return hold("ambiguous_periodic_pattern")
    if grid["local_motion"]:
        windows = {"local_motion_check": {"small_windows": grid["local_motion"]}}
        return dict(
            grade,
            level="local_conflict",
            action="review_region",
            grid_reason="local_motion",
            target_local_boxes=_regions({}, windows),
        )

    cells = set()
    matches = grid["matches"]
    for row in matches:
        if (
            not isinstance(row, dict)
            or any(type(row.get(k)) is not int or row[k] not in range(48, 209, 40) for k in ("x", "y"))
            or type(row.get("scale")) is not int
            or row["scale"] not in (0, 1)
            or any(
                not _finite(row.get(k)) for k in ("dx", "dy", "ncc", "psr", "roundtrip", "prominence")
            )
            or max(abs(row["dx"]), abs(row["dy"])) > 12
            or not (
                0.15 <= row["ncc"] <= 1.00001
                and row["psr"] >= 3
                and 0 <= row["roundtrip"] <= 0.8
                and 0.035 <= row["prominence"] <= 2
            )
        ):
            return hold("invalid_grid")
        key = row["x"], row["y"], row["scale"]
        if key in cells:
            return hold("duplicate_grid_cell")
        cells.add(key)

    def length(m):
        return hypot(m["dx"], m["dy"])

    def gap(a, b):
        return hypot(a["dx"] - b["dx"], a["dy"] - b["dy"])

    def separation(a, b):
        return hypot(a["x"] - b["x"], a["y"] - b["y"])

    grade.update(grid_matches=len(matches), grid_max_px=max(map(length, matches), default=None))
    distant = [m for m in matches if length(m) > ESTIMATE_LIMIT]
    # Coherent displaced regions and distinct high-correlation peaks are vetoes.
    # A weak isolated peak in a changed area cannot establish a displacement.
    if any(m["ncc"] >= 0.55 for m in distant) or any(
        min(m["psr"], n["psr"]) >= 4.5 and separation(m, n) >= 56 and gap(m, n) < 1.25
        for m in distant
        for n in distant
    ):
        return dict(
            grade,
            level="motion_risk",
            action="review_region",
            grid_reason="displaced_grid",
            target_local_boxes=[[m["x"] - 36, m["y"] - 36, 72, 72] for m in distant[:8]],
        )
    if grade["level"] == "small_motion":
        return dict(grade, grid_reason="original_support")

    # For expansion only, even a weak neighbouring cluster is reason to defer.
    for i, m in enumerate(distant):
        for n in distant[i + 1 :]:
            if 40 <= separation(m, n) <= 80 and gap(m, n) <= 1.5 and max(m["ncc"], n["ncc"]) >= 0.25:
                return dict(
                    grade,
                    level="motion_risk",
                    action="review_region",
                    grid_reason="neighbour_disagreement",
                    target_local_boxes=[[v["x"] - 36, v["y"] - 36, 72, 72] for v in (m, n)],
                )

    original = _observations(initial["phase"], initial["rigid"])
    if len(original) > 1:
        return hold("inconsistent_original")
    near = [
        m
        for m in original + matches
        if "x" in m
        and "y" in m
        and length(m) <= GRID_SUPPORT_LIMIT
        and all(gap(m, v) <= 1.5 for v in original)
    ]
    # Two scales of the same patch must never count as two locations.
    for i, m in enumerate(near):
        for n in near[i + 1 :]:
            if separation(m, n) >= 80 and gap(m, n) <= 1.5:
                return dict(
                    grade,
                    level="grid_support",
                    action="request_permission",
                    grid_reason="separated_matches",
                    observations=2,
                    max_observed_px=max(length(m), length(n)),
                    support_limit_px=GRID_SUPPORT_LIMIT,
                    support_sites=[[v["x"], v["y"]] for v in (m, n)],
                    support_gap_px=gap(m, n),
                )
    return dict(grade, grid_reason="insufficient_grid_support")
