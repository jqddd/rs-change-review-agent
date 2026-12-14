"""Scene C diagnostics for measured image quality and verified pixel support."""

from collections.abc import Sequence

import numpy as np


def summarize_window_support(restored_labels: np.ndarray, joint_support: np.ndarray) -> dict:
    """Count coverage on a caller-verified common T1 target grid.

    Pass the restored 0/1/255 labels and the independently verified paired
    validity mask using the same target bounds. Label 255 denotes NoData.
    Change pixels are candidate counts and are unavailable without coverage.
    """
    labels = np.asarray(restored_labels)
    support = np.asarray(joint_support)
    if labels.ndim != 2 or labels.size == 0 or labels.shape != support.shape:
        raise ValueError("labels and support must have the same nonempty 2-D shape")
    if labels.dtype != np.uint8 or not np.isin(labels, (0, 1, 255)).all():
        raise ValueError("restored labels must be uint8 with values 0, 1 or 255")
    if support.dtype not in (np.bool_, np.uint8) or not np.isin(support, (0, 1)).all():
        raise ValueError("joint support must be a Boolean or uint8 binary mask")
    covered = labels != 255
    if np.any(covered & (support == 0)):
        raise ValueError("restored labels cover pixels outside joint support")

    joint_valid_pixels = int(np.count_nonzero(support))
    covered_pixels = int(np.count_nonzero(covered))
    return {
        "total_pixels": int(labels.size),
        "joint_valid_pixels": joint_valid_pixels,
        "covered_pixels": covered_pixels,
        "uncovered_valid_pixels": joint_valid_pixels - covered_pixels,
        "unsupported_pixels": int(labels.size) - joint_valid_pixels,
        "change_pixels": int(np.count_nonzero(labels == 1)) if covered_pixels else None,
    }


def assess_pair_quality(
    flags: Sequence[str] | None,
    *,
    total_pixels: int,
    joint_valid_pixels: int | None,
) -> dict:
    """Classify quality evidence without assigning downstream release eligibility.

    Supply flags from the quality tool and a paired support count from verified
    input or coverage evidence. None denotes missing evidence in either case.
    """
    if type(total_pixels) is not int or total_pixels <= 0:
        raise ValueError("total_pixels must be a positive integer")
    if joint_valid_pixels is not None and (
        type(joint_valid_pixels) is not int or not 0 <= joint_valid_pixels <= total_pixels
    ):
        raise ValueError("joint_valid_pixels must be between zero and total_pixels")
    if flags is not None and (
        not isinstance(flags, Sequence)
        or isinstance(flags, (str, bytes, bytearray))
        or any(not isinstance(flag, str) or not flag.strip() for flag in flags)
    ):
        raise ValueError("flags must be a sequence of nonempty strings or None")

    reasons = []
    if joint_valid_pixels is None:
        reasons.append("joint_support_unverified")
    elif joint_valid_pixels == 0:
        reasons.append("no_joint_support")
    elif joint_valid_pixels < total_pixels:
        reasons.append("partial_joint_support")
    if flags is None:
        reasons.append("quality_measurements_missing")
    elif flags:
        reasons.append("heuristic_quality_flags")

    classification = "risk" if reasons else "normal"
    if joint_valid_pixels == 0:
        classification = "unusable"
    return {
        "classification": classification,
        "reasons": reasons,
        "heuristic_flags": None if flags is None else list(flags),
        "total_pixels": total_pixels,
        "joint_valid_pixels": joint_valid_pixels,
    }
