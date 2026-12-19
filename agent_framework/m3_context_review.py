"""Review-only contextual supplement. No MCP admission, state changes, publication or resampling outputs."""
from __future__ import annotations

from math import hypot, isfinite
import cv2
import numpy as np
from algorithms.registration.context_audit import context_measure, candidate, postcheck
from algorithms.registration.local_flow import residual_flow
from algorithms.registration.motion import apply_translation
from .m3_dispatch import Conditions, Unavailable

VERSION = "v2_motion_advisory_1"
VETO = 8


def eligible(base):
    """The original rejection remains in force, even if a review proposal exists."""
    return (base.get("accepted") is False and base.get("repaired") is False
            and base.get("raw") == "unknown" and base.get("grade") == "motion_risk"
            and base.get("action") == "review_region")


def context_review(first, second, x, y, measure_v2, conditions: Conditions, *, budget=4):
    """Request the original M3, then optionally inspect the native 512 context for a human reviewer.

    Input provenance, permissions and the original decision are supplied by the trusted host.
    No fallback can write a mask or turn a pre-existing rejection into a positive decision.
    """
    calls = []
    diagnostics = {}

    def finish(reason, *, action="review", suggestion=None):
        return dict(version=VERSION, action=action, reason=reason, offset=None,
                    suggested_sampling_offset=suggestion, calls=calls, evidence=diagnostics,
                    shadow=True, alignment_verified=False, publishable=False)

    if type(budget) is not int or not 0 <= budget <= 10:
        raise ValueError("Invalid evidence budget")
    if not all(v is True for v in (conditions.source_verified, conditions.grid_comparable,
                                   conditions.quality_usable, conditions.full_support, conditions.allow_preview)):
        return finish("host_precondition", action="stop")
    if (not all(isinstance(a, np.ndarray) and a.dtype == np.uint8 and a.ndim == 3 and
                a.shape[2] == 3 for a in (first,second)) or second.shape != first.shape or
            type(x) is not int or type(y) is not int or not 0 <= x <= first.shape[1] - 256 or
            not 0 <= y <= first.shape[0] - 256):
        return finish("invalid_frame", action="stop")

    try:
        if not budget:
            return finish("budget_exhausted")
        calls.append("m3")
        base = measure_v2(first[y:y+256,x:x+256], second, x, y)
        if not isinstance(base, dict) or type(base.get("accepted")) is not bool or type(base.get("repaired")) is not bool:
            return finish("missing_baseline", action="stop")
        diagnostics["baseline"] = base
        if base.get("action") == "stop" or base.get("raw") == "mismatch":
            return finish("base_stop", action="stop")
        if not eligible(base):
            return finish("keep_original_decision", action="retain_base")
        if conditions.allow_translation is not True:
            return finish("translation_not_permitted")
        if min(first.shape[:2]) < 512:
            return finish("missing_context")
        if len(calls) >= budget:
            return finish("budget_exhausted")
        u = min(max(0, x-128), first.shape[1]-512)
        v = min(max(0, y-128), first.shape[0]-512)
        a, b = (src[v:v+512,u:u+512] for src in (first,second))
        x, y = x-u, y-v
        calls.append("context")
        field = context_measure(a, b, x, y)
        diagnostics.update(context=field, bounds=[u,v,512,512])
        reason, d = candidate(field, True, min_inner=2, min_outer=6, center_fraction=.65,
                              max_gap=1.25, min_translation=3.0)
        if d is None:
            return finish(reason)
        if (len(d) != 2 or not all(type(z) in (int,float) and isfinite(z) for z in d) or
                not 2.8 <= hypot(*d) <= 11.65):
            return finish("no_supported_translation")
        if len(calls) >= budget:
            return finish("budget_exhausted")
        calls.append("local_residual")
        checked = postcheck(a,b,x,y,d)
        diagnostics["local_residual"] = checked
        if checked.get("usable") is not True or checked.get("reason") != "review_only":
            return finish(checked.get("reason", "insufficient_target_support"))
        if len(calls) >= budget:
            return finish("budget_exhausted")
        calls.append("lk")
        second_chip = apply_translation(b,x,y,d)
        if second_chip is None:
            return finish("missing_border")
        flow = residual_flow(a[y:y+256,x:x+256], second_chip)
        diagnostics["lk"] = flow
        votes = flow.get("votes")
        if flow.get("usable") is not True or type(votes) is not int or votes < 0:
            return finish("flow_unavailable")
        if votes >= VETO:
            return finish("local_flow_conflict")
        return finish("human_review_only", suggestion=list(d))
    except (Unavailable, FileNotFoundError, ImportError):
        return finish("unavailable")
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError, cv2.error):
        return finish("invalid_evidence", action="stop")
