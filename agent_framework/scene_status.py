"""Evaluate structured Scene C receipts for a single request attempt."""

from dataclasses import dataclass
from typing import Literal


Conversation = Literal["unknown", "running", "finished", "failed"]
DeliveryKind = Literal["strict_full", "strict_partial", "authorized_estimate"]
Business = Literal[
    "no_result", "candidate_only", "reviewed", "statistics_ready",
    "diagnosis", "technical_failure", "strict_full", "strict_partial", "authorized_estimate",
]


@dataclass(frozen=True)
class MaskScope:
    """Verified identity of the ordered input pair, target grid, mask and valid support."""

    request_id: str
    attempt_id: str
    input_grid_id: str
    mask_id: str
    valid_support_id: str


@dataclass(frozen=True)
class DeliveryReceipt:
    scope: MaskScope
    kind: DeliveryKind


@dataclass(frozen=True)
class SceneStatus:
    conversation: Conversation
    business: Business
    has_candidate: bool
    review_verified: bool
    statistics_verified: bool
    publication_observed: bool


def evaluate_scene_status(
    request_id: str,
    attempt_id: str,
    *,
    conversation: Conversation = "unknown",
    candidate_observed: bool = False,
    candidate: MaskScope | None = None,
    review: MaskScope | None = None,
    statistics: MaskScope | None = None,
    eligibility: DeliveryReceipt | None = None,
    publication: DeliveryReceipt | None = None,
    publication_observed: bool = False,
    diagnosis: bool = False,
    technical_failure: bool = False,
) -> SceneStatus:
    """Classify evidence independent of the assistant's completion claims.

    Candidate observation records a prediction without a complete verified binding.
    Review and statistics scopes come from successful independent checks of the
    selected mask and its support. Eligibility attests to prerequisites for the
    indicated kind, including explicit permission for an estimate. Publication
    observation records a real delivery event even if its binding is incomplete.
    Diagnosis and technical failure refer to the final disposition of the attempt.
    Callers verify artifacts and receipts before supplying scopes. No ground truth
    or inference about the correctness of an empty mask is used here.
    """
    bound = candidate is not None and (
        (candidate.request_id, candidate.attempt_id) == (request_id, attempt_id)
        and all(isinstance(value, str) and value.strip() for value in (
            request_id, attempt_id, candidate.input_grid_id, candidate.mask_id,
            candidate.valid_support_id,
        ))
    )
    has_candidate = candidate_observed or bound
    review_verified = bound and candidate == review
    statistics_verified = bound and candidate == statistics

    business: Business = "no_result"
    if technical_failure:
        business = "technical_failure"
    elif diagnosis:
        business = "diagnosis"
    elif (
        review_verified and statistics_verified
        and publication is not None and publication == eligibility
        and publication.scope == candidate
        and publication.kind in ("strict_full", "strict_partial", "authorized_estimate")
    ):
        business = publication.kind
    elif review_verified and statistics_verified:
        business = "statistics_ready"
    elif review_verified:
        business = "reviewed"
    elif has_candidate:
        business = "candidate_only"

    return SceneStatus(
        conversation, business, has_candidate, review_verified,
        statistics_verified, publication_observed or publication is not None,
    )
