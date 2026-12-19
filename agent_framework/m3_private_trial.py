"""Opt-in M3 trial for a trusted T01 host. Internal candidates only.

The host supplies local inference and an explicitly authorized numeric reviewer.
This module never reads credentials, calls a provider, estimates data provenance,
or bypasses the host's M2/M3 hard stops. No outcome authorizes publication.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from algorithms.registration.m3_post_evidence import post_evidence
from algorithms.registration.m3_post_followup import ReviewLayers, review_layers
from algorithms.registration.m3_post_support import SupportMap, support_map
from .m3_dispatch import Conditions
from .m3_facts import eligibility
from .m3_post_review import decide, payload


@dataclass(frozen=True)
class PrivateReview:
    action: str
    reason: str
    next_step: str
    detector_calls: int = 0
    reviewer_calls: int = 0
    confidence: int | None = None
    pair_sha256: str | None = None
    original_sha256: str | None = None
    layers: ReviewLayers | None = None
    local_support: SupportMap | None = None
    support_status: str = "not_run"

    @property
    def public_delivery(self):
        return False


def _image(value):
    if not isinstance(value, np.ndarray) or value.shape != (256, 256, 3) or value.dtype != np.uint8:
        raise ValueError("Expected native RGB 256")
    return np.ascontiguousarray(value).copy()


def _binary(value):
    if (not isinstance(value, np.ndarray) or value.shape != (256, 256)
            or value.dtype != np.uint8 or not np.isin(value, (0, 1)).all()):
        raise ValueError("Expected native binary mask")
    return value.copy()


def trial(*, before, after, conditions, grade, user, detect, measure, reviewer,
          local_matcher=None):
    """Synchronous worker for the fixed internal screening brief in m3_post_review.

    The host checks source hashes and task/brief compatibility, derives grade with
    grade_geometry, and supplies a user goal from m3_agent.goal. detect(T1,T2)
    stages private artifacts locally and returns a binary mask on the native grid.
    measure(T1,T2) returns the frozen numeric geometry schema. reviewer(payload)
    returns the single raw JSON decision. No retries or subsequent data transfers.
    Supply local_matcher only with a separate budget for optional offline
    correspondence analysis. No correspondence can authorize public delivery.
    """
    if (not isinstance(conditions, Conditions)
            or not all(v is True for v in (conditions.source_verified, conditions.grid_comparable,
                                            conditions.quality_usable, conditions.full_support,
                                            conditions.allow_preview))
            or not isinstance(grade, dict) or eligibility(grade) is None):
        return PrivateReview("blocked", "ineligible_input", "original_host_policy")
    if not isinstance(user, dict) or user.get("strict") is not False:
        return PrivateReview("blocked", "strict_only", "original_host_policy")
    if (type(user.get("max_probes")) is not int or user["max_probes"] != 2
            or not all(callable(v) for v in (detect, measure, reviewer))):
        return PrivateReview("blocked", "insufficient_budget_or_tools", "manual_review")

    detector_calls = reviewer_calls = 0
    pair = original = None
    try:
        a, b = _image(before), _image(after)
        pair = sha256(a.tobytes()+b.tobytes()).hexdigest()
        detector_calls += 1
        mask = _binary(detect(a.copy(), b.copy()))
        original = sha256(mask.tobytes()).hexdigest()
        detector_calls += 1
        flip = _binary(detect(a[:, ::-1].copy(), b[:, ::-1].copy()))[:, ::-1].copy()
        geometry = measure(a.copy(), b.copy())
        post, locations = post_evidence(a, b, mask, flip)
        request = payload(geometry, post)
        reviewer_calls += 1
        answer = decide(reviewer(request))
    except Exception:
        # Untrusted provider errors and file paths are not part of the result.
        return PrivateReview("failed", "incomplete_trial", "manual_review",
                             detector_calls, reviewer_calls, None, pair, original)

    layers = None
    support = None
    support_status = "not_run"
    next_step = {"keep": "retain_private", "reject": "verify_pair",
                 "repair": "request_correction" if conditions.allow_translation is True else "manual_review",
                 "review": "local_review"}[answer["action"]]
    if (answer["action"] == "review" or
            (answer["action"] == "keep" and local_matcher is not None)):
        try:
            layers = review_layers(a, b, mask, flip, post, locations)
            if local_matcher is not None:
                matches = local_matcher(a.copy(), b.copy())
                support = support_map(a, b, mask, flip, post, locations, matches, layers=layers)
                support_status = "measured"
        except Exception:
            support_status = "unavailable"
            next_step = "manual_review"
    return PrivateReview(answer["action"], answer["reason"], next_step,
                         detector_calls, reviewer_calls, answer["confidence"], pair, original, layers,
                         support, support_status)
