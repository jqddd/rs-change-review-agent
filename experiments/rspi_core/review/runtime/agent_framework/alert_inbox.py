"""Order *copies* for extra human review, after the original delivery and notice.

This module neither accesses images nor influences inference or notification timing.
A review marker indicates uncertainty. Only a reviewer can decide an individual case.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable

from agent_framework.alert_notification import notification_plan


@dataclass(frozen=True)
class ReviewItem:
    """Minimum information needed to prioritise one previously delivered candidate."""

    uncertain: bool
    changed_pixels: int
    total_pixels: int

    def __post_init__(self):
        if (type(self.uncertain) is not bool or type(self.changed_pixels) is not int
                or type(self.total_pixels) is not int or not 0 < self.changed_pixels < self.total_pixels):
            raise ValueError("Expected a valid non-uniform detection")

    @classmethod
    def from_receipt(cls, verified_receipt, *, changed_pixels, total_pixels):
        """Use trusted local receipts and counts derived from their verified binary masks."""
        plan = notification_plan(verified_receipt, changed_pixels=changed_pixels,
                                 total_pixels=total_pixels)
        if not plan["candidate"]:
            return None
        # Even inconsistent or future flags cannot remove an item from this list.
        suspect = plan["lane"] in ("flag_as_uncertain", "verify_before_alert")
        return cls(suspect, changed_pixels, total_pixels)


def review_order(items: Iterable[ReviewItem]) -> list[int]:
    """Return each original position exactly once. Equal fractions retain arrival order."""
    def key(entry):
        _, item = entry
        if not isinstance(item, ReviewItem):
            raise TypeError("Expected ReviewItem")
        return (not item.uncertain, Fraction(item.changed_pixels, item.total_pixels))

    return [idx for idx, _ in sorted(enumerate(items), key=key)]
