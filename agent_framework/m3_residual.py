"""Dense local motion can veto a candidate, never create a new permission."""
from math import hypot, isfinite


def residual_check(data):
    # LK samples every 6 pixels within radius 24. At most 49 sampled sites
    # can agree with one location. Require a strict majority and >3 px motion.
    if data.get("method") != "bidirectional_lk_v1" or data.get("usable") is not True:
        raise ValueError("missing_motion_evidence")
    votes, p = data["votes"], data["point"]
    if type(votes) is not int or not 0 <= votes <= 49 or (votes == 0) != (p is None):
        raise ValueError("invalid_motion_votes")
    distance = 0.
    if p is not None:
        if (not isinstance(p, list) or len(p) != 4
                or not all(type(v) in (int, float) and isfinite(v) for v in p)
                or not all(type(v) is int and v in range(10,247,6) for v in p[:2])):
            raise ValueError("invalid_motion_peak")
        distance = hypot(*p[2:])
        if not 2.3999 <= distance <= 13.0001:
            raise ValueError("invalid_motion_length")
    return dict(method="bidirectional_lk_v1", votes=votes, point=p, displacement_px=distance,
                veto=votes >= 25 and distance > 3)


def final_check(data, *, branch=None):
    result = residual_check(data)
    n, peak = data["patch_votes"], data["patch_peak"]
    # Eight spatially replicated small templates are required for the patch veto.
    if (data.get("patch_method") != "reciprocal_18px_v1" or type(data.get("periodic")) is not bool
            or type(n) is not int or not 0 <= n <= 29 or (n==0) != (peak is None)):
        raise ValueError("invalid_residual_summary")
    if peak is not None and (not isinstance(peak, list) or len(peak)!=4
            or not all(type(v) is int for v in peak)
            or not all(v in range(24,233,8) for v in peak[:2])
            or not all(abs(v)<=12 for v in peak[2:]) or hypot(*peak[2:])<=3):
        raise ValueError("invalid_residual_site")
    patch_veto = n >= 8 and hypot(*peak[2:]) > 4
    # Reconsidered small translations have strong, distributed support for a
    # near-rigid motion. A smaller *local* cluster over 4px contradicts it.
    cluster_veto = branch == "small_shift" and (
        (result["votes"] >= 4 and result["displacement_px"] > 4)
        or (n >= 4 and hypot(*peak[2:]) > 4))
    return dict(result, patch_method=data["patch_method"], patch_votes=n, patch_peak=peak,
                periodic=data["periodic"], flow_veto=result["veto"], patch_veto=patch_veto,
                cluster_veto=cluster_veto,
                veto=result["veto"] or patch_veto or data["periodic"] or cluster_veto)
