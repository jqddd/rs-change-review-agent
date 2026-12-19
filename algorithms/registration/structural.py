"""Independent displacement proposals and area landmarks for Scene C RGB256.

A displacement (dx, dy) samples T2 at T1 + (dx, dy). The large-window
checker sees only the current input pair, never a proposed transformation,
the dataset name, a change label, or any previous inlier mask.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .landmarks import _phase, _repeating, fit_landmarks, phase_evidence, rigid_evidence

IMPLEMENTATION = "scene_m3_structure_3"
MAX_SHIFT = 12.0


@dataclass(frozen=True)
class Peak:
    center: np.ndarray
    location: np.ndarray
    score: float
    prominence: float
    psr: float
    curvature: float


def gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)


def _check(a, b):
    if any(im.shape != (256, 256) or im.dtype != np.float32 or not np.isfinite(im).all()
           for im in (a, b)):
        raise ValueError("Geometry requires two finite float32 256x256 luminance planes")


def _structure(image: np.ndarray, *, gradients: bool) -> np.ndarray:
    # Remove local brightness bias, then normalise for contrast and bound hot pixels.
    p = cv2.GaussianBlur(image, (0, 0), .75)
    gx = cv2.Sobel(p, cv2.CV_32F, 1, 0, ksize=3, scale=.125)
    gy = cv2.Sobel(p, cv2.CV_32F, 0, 1, ksize=3, scale=.125)
    scale = cv2.GaussianBlur(np.sqrt(gx*gx + gy*gy + 1), (0, 0), 4)
    detail = np.clip((p - cv2.GaussianBlur(p, (0, 0), 3)) / (scale + .5), -3., 3.)
    if gradients:
        return np.stack((gx / scale, gy / scale, .6 * detail), axis=2)
    return detail


def _peak(a, b, x, y, radius, search):
    left, top = max(0, x-radius-search), max(0, y-radius-search)
    template = a[y-radius:y+radius, x-radius:x+radius]
    area = b[top:y+radius+search, left:x+radius+search]
    if template.shape[:2] != (2*radius, 2*radius) or template.std() < .08:
        return None
    correlation = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
    _, best, _, (u, v) = cv2.minMaxLoc(correlation)
    if best < .12 or not (0 < u < correlation.shape[1]-1 and 0 < v < correlation.shape[0]-1):
        return None
    lo = np.array([correlation[v, u-1], correlation[v-1, u]], dtype=float)
    hi = np.array([correlation[v, u+1], correlation[v+1, u]], dtype=float)
    curvature = 2*best - lo - hi
    if curvature.min() < .005:
        return None
    center = np.array([left + radius + u, top + radius + v])
    location = center if best >= .99999 else center + .5*(hi-lo)/curvature
    correlation[max(0, v-3):v+4, max(0, u-3):u+4] = -2
    sidelobes = correlation[correlation >= -1]
    if not sidelobes.size:
        return None
    psr = (best - sidelobes.mean()) / (sidelobes.std() + 1.e-7)
    return Peak(center, location, best, float(best-sidelobes.max()), float(psr), float(curvature.min()))


def _match_pair(a, b, x, y, *, global_search=False, patch_radius=40):
    # Independent fixed-centre searches for the large translation proposal.
    # For a landmark, reverse the search at the actual forward match.
    radius, search = (112, 16) if global_search else (patch_radius, 12)
    f = _peak(a, b, x, y, radius, search)
    if f is None:
        return None
    point = np.array([x, y]) if global_search else f.center
    r = _peak(b, a, *point, radius, search)
    if r is None:
        return None
    forward = f.location - [x, y]
    backward = r.location - point
    dx, dy = .5 * (forward - backward)
    return dict(x=x, y=y, dx=float(dx), dy=float(dy), ncc=min(f.score, r.score),
                prominence=min(f.prominence, r.prominence), psr=min(f.psr, r.psr),
                roundtrip=float(np.linalg.norm(forward + backward)))


def _wide_motion(a, b, phase, match):
    """Distinguish sparse support from a local-only shift, never resolve a contradiction.

    A global proposal requires four non-overlapping 128px regions and every
    trustworthy 64px observation to agree with a reciprocal detail match.
    This can propose a correction only. The candidate still needs a new fit.
    """
    p = phase["global_phase"]
    if (p["response"] < .75 or match["ncc"] < .90 or match["roundtrip"] > .2 or
            match["prominence"] < .10 or match["psr"] < 4.):
        return None
    reliable = [t for t in phase["tiles"] if t["response"] >= .45]
    def agrees(t):
        return np.hypot(t["dx"]-match["dx"], t["dy"]-match["dy"]) <= .6
    if not reliable or not agrees(p) or not all(agrees(t) for t in reliable):
        return None
    a, b = (im-cv2.GaussianBlur(im, (0, 0), 3) for im in (a, b))
    quadrants = []
    for y in (0, 128):
        for x in (0, 128):
            t = _phase(a[y:y+128, x:x+128], b[y:y+128, x:x+128])
            if t["response"] < .70 or not agrees(t):
                return None
            quadrants.append(dict(x=x, y=y, **t))
    return quadrants


def _translation(a, b, phase) -> dict:
    """Propose one bounded, signed translation from concordant independent peaks."""
    p = phase["global_phase"]
    result = dict(eligible=False, reason="insufficient_translation_evidence")
    sparse = phase["reason"] == "localized_phase_displacement"
    if phase["status"] == "refused" and not sparse:
        return dict(result, reason="local_motion_conflict")
    if p["response"] < .14:
        return result
    match = _match_pair(_structure(a, gradients=False), _structure(b, gradients=False),
                        128, 128, global_search=True)
    if match is None:
        return result
    result["reciprocal_detail"] = match
    dx, dy = match["dx"], match["dy"]
    error = float(np.hypot(p["dx"] - dx, p["dy"] - dy))
    result["phase_difference_px"] = error
    if sparse or (match["ncc"] < .15 or match["prominence"] < .04 or match["psr"] < 5
                  or match["roundtrip"] > .35 or error > .8):
        quadrants = _wide_motion(a, b, phase, match)
        if not quadrants:
            return result
        result["quadrant_phase"] = quadrants
    if _repeating(a) or _repeating(b):
        return dict(result, reason="ambiguous_periodic_pattern")
    length = np.hypot(dx, dy)
    result.update(sampling_offset=[dx, dy], magnitude_px=float(length))
    if length <= 1:
        return dict(result, reason="no_material_translation")
    if length > MAX_SHIFT:
        return dict(result, reason="shift_outside_repair_range")
    return dict(result, eligible=True, reason="corroborated_translation")


def inspect_phase(a: np.ndarray, b: np.ndarray) -> dict:
    _check(a, b)
    phase = phase_evidence(a, b)
    proposal = _translation(a, b, phase)
    phase.update(implementation=IMPLEMENTATION, proposal=proposal, raw_phase_status=phase["status"],
                 raw_phase_reason=phase["reason"])
    if proposal["eligible"]:
        if phase["status"] == "aligned":
            phase.update(status="refused", reason="conflicting_local_displacement")
            phase["local_motion_check"] = {"status": "conflict"}
            proposal.update(eligible=False, reason="local_motion_conflict")
        elif phase["reason"] == "localized_phase_displacement" and proposal.get("quadrant_phase"):
            phase.update(status="misaligned", reason="translation_confirmed_in_all_quadrants",
                         local_motion_check={"status": "misaligned"})
        elif phase["status"] == "unknown":
            phase.update(status="misaligned", reason="phase_and_detail_translation")
    return phase


def _area_landmarks(a, b):
    f, g = _structure(a, gradients=True), _structure(b, gradients=True)
    for y in (49, 102, 154, 207):
        for x in (49, 102, 154, 207):
            m = _match_pair(f, g, x, y)
            if m is None or m["prominence"] < .025 or m["psr"] < 3.3 or m["roundtrip"] > .55:
                continue
            # A window that jumps to a different feature when its support changes
            # is ambiguous. This is checked before, and independently of, fitting.
            inner = _match_pair(f, g, x, y, patch_radius=32)
            if inner is None or inner["psr"] < 2.6 or inner["roundtrip"] > .85:
                continue
            disagreement = float(np.hypot(m["dx"]-inner["dx"], m["dy"]-inner["dy"]))
            if disagreement <= .45:
                yield dict(m, scale_disagreement_px=disagreement)


def _rigid_candidate(a: np.ndarray, b: np.ndarray) -> dict:
    """Fallback only on insufficient evidence. Preserve hard vetoes and all residuals."""
    _check(a, b)
    first = rigid_evidence(a, b)
    first["implementation"] = IMPLEMENTATION
    first["landmark_source"] = "corner_ncc"
    if first["reason"] not in {"insufficient_reciprocal_landmarks", "insufficient_spatial_coverage"}:
        return first
    second = fit_landmarks(a, b, list(_area_landmarks(a, b)))
    second.update(implementation=IMPLEMENTATION, landmark_source="area_gradient_ncc",
                  corner_check=first)
    if second["status"] == "aligned":
        # A coherent group of original, displaced points precludes using the fallback
        # as an identity certificate, even when that group alone lacks spatial spread.
        shifts = np.array([[p["dx"], p["dy"]] for p in first["anchors"]])
        if len(shifts) >= 2:
            pairs = np.linalg.norm(shifts[:, None] - shifts[None, :], axis=2)
            if ((np.linalg.norm(shifts, axis=1) > 1.5) & ((pairs <= .85).sum(1) >= 2)).any():
                second.update(status="refused", reason="conflicting_local_displacement",
                              local_motion_check={"status": "conflict"})
    return second


def _local_conflict(a: np.ndarray, b: np.ndarray):
    """Veto an identity if a small region has its own reliable displacement.

    Test small windows independently of the rigid fit. A near-perfect unique
    reciprocal match or a group of nearby, consistent reciprocal matches suffice.
    Weak texture, ambiguous repeats and unmatched change are not displacement
    evidence. Absence of a veto is never positive evidence for alignment.
    """
    if np.array_equal(a, b):
        return None
    size, search = 14, 12

    def peak(src, dst, x, y):
        patch = src[y:y+size, x:x+size]
        left, top = max(0, x-search), max(0, y-search)
        area = dst[top:y+size+search, left:x+size+search]
        corr = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv2.minMaxLoc(corr)
        dx, dy = left+u-x, top+v-y
        if score < .78 or dx*dx + dy*dy <= 1.5**2 or patch.std() < .4:
            return None
        gain = score - corr[y-top, x-left]
        corr[max(0, v-2):v+3, max(0, u-2):u+3] = -2
        margin = float(min(gain, score - corr.max()))
        # Weak contrast magnifies quantisation noise. Only use such peaks
        # when their distinctiveness and spatial replication compensate.
        if score >= .989 and margin >= .08:
            need = 1
        elif score >= .91 and margin >= .08:
            need = 2
        elif (score >= .97 and margin >= .015) or margin >= .16:
            need = 3
        else:
            return None
        return dx, dy, score, margin, need

    found = []
    for y in range(0, 257-size, 8):
        for x in range(0, 257-size, 8):
            if np.array_equal(a[y:y+size, x:x+size], b[y:y+size, x:x+size]):
                continue
            forward = peak(a, b, x, y)
            if forward is None:
                continue
            dx, dy, score = forward[:3]
            backward = peak(b, a, x+dx, y+dy)
            if backward is None or backward[:2] != (-dx, -dy):
                continue
            m = dict(x=x, y=y, dx=dx, dy=dy, ncc=min(score, backward[2]), size=size,
                     margin=min(forward[3], backward[3]), need=max(forward[4], backward[4]))
            if m["need"] == 1:
                return [m]
            nearby = [p for p in found if p["dx"] == dx and p["dy"] == dy
                      and (p["x"]-x)**2 + (p["y"]-y)**2 <= 36**2]
            if len(nearby) >= 2:
                return [*nearby[:2], m]
            if nearby and nearby[0]["need"] == m["need"] == 2:
                return [nearby[0], m]
            found.append(m)
    return None


def inspect_rigid(a: np.ndarray, b: np.ndarray) -> dict:
    result = _rigid_candidate(a, b)
    if result["status"] == "aligned":
        conflict = _local_conflict(a, b)
        if conflict:
            result.update(status="refused", reason="conflicting_local_displacement",
                          local_motion_check={"status": "conflict", "small_windows": conflict})
    return result


def inspect(a: np.ndarray, b: np.ndarray) -> dict:
    """Summarize evidence for the native workflow. Only a rigid identity can verify."""
    phase, rigid = inspect_phase(a, b), inspect_rigid(a, b)
    states = {phase["status"], rigid["status"]}
    if ("refused" in states or {"aligned", "misaligned"} <= states or
            any(s["local_motion_check"]["status"] == "conflict" for s in (phase, rigid))):
        status, reason = "refused", "conflicting_geometry"
    elif rigid["status"] == "aligned":
        status, reason = "aligned", "distributed_identity_within_one_pixel"
    elif "misaligned" in states:
        status, reason = "misaligned", "measured_displacement"
    else:
        status, reason = "unknown", "insufficient_distributed_landmarks"
    return dict(status=status, reason=reason, method=IMPLEMENTATION, phase=phase, rigid=rigid,
                alignment_verified=status == "aligned")
