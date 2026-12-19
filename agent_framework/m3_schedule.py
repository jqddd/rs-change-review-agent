"""Schedule only V2 evidence that can affect the decision. No new admissibility rules."""
from math import hypot
from .m3_policy import ESTIMATE_LIMIT, POLICY, measurement_advice, _observations


def needs_grid(initial):
    """Combined window verifier. A local veto or a pre-existing hold cannot be reversed."""
    if initial["status"] != "unknown":
        return False
    prior = measurement_advice(initial, verified=False, repaired=False, repair_reason=None, policy=POLICY)
    return ("observations" in prior
            and prior["action"] in ("request_permission", "request_evidence"))


def phase_may_use_grid(phase):
    """Split service. Do not skip the rigid verifier, only the optional grid.

    Before rigid landmarks are known, a small phase shift alone cannot safely skip
    the supplemental evidence. Keep measuring on incomplete legacy phase receipts.
    """
    if phase["status"] not in ("unknown", "aligned"):
        return False
    if phase.get("implementation") != "scene_m3_structure_3":
        return True
    if (phase.get("local_motion_check", {}).get("status") == "conflict"
            or phase.get("proposal", {}).get("reason") == "ambiguous_periodic_pattern"):
        return False
    try:
        votes = _observations(phase, {"anchors": []})
    except (KeyError, ValueError, TypeError):
        return True
    return not any(hypot(v["dx"], v["dy"]) > ESTIMATE_LIMIT for v in votes)
