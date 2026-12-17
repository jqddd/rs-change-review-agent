"""Audit fixed LEVIR overlap evidence before selecting the handoff mask."""
import json

import numpy as np

from agent_framework import native_grid_review
from mcp_services import levir_overlap


def audit(receipt, pair, initial, initial_sha256, result):
    if isinstance(result, dict) and set(result) == {"text"}:
        result = json.loads(result["text"])
    if isinstance(result, dict) and set(result) == {"result"}:
        result = result["result"]
    target = receipt["window"]
    base = dict(path=initial, sha256=initial_sha256)
    if result["status"] != "checked":
        raise ValueError(result.get("reason", "overlap tool did not complete"))
    if (result["initial"] != base or result["target"] != target
            or result["checkpoint_sha256"] != levir_overlap.CHECKPOINT):
        raise ValueError("Overlap evidence binds a different mask, native window, or checkpoint")
    parents = levir_overlap.bound_parents(receipt, pair)
    windows = result["windows"]
    boxes = levir_overlap.boxes(target, receipt["parent_shape"])
    if len(boxes) < 2 or [window["box"] for window in windows] != boxes:
        raise ValueError("Incorrect overlap positions")
    predictions = []
    for window in windows:
        for role, parent in parents.items():
            item = window["inputs"][role]
            tile = levir_overlap.read_rgb(levir_overlap.load_artifact(item))
            if (levir_overlap.digest(tile.tobytes()) != item["rgb_sha256"]
                    or not np.array_equal(tile, levir_overlap.crop(parent, window["box"]))):
                raise ValueError("Overlap input does not reproduce native crop pixels")
        predictions.append(levir_overlap.mask(levir_overlap.load_artifact(window["prediction"])))
    original = levir_overlap.mask(levir_overlap.load_artifact(base))
    if not np.array_equal(original, predictions[0]):
        raise ValueError("Zero-offset prediction differs from M5")
    candidate, owner = levir_overlap.compose(target, boxes, predictions)
    recorded_candidate = levir_overlap.mask(levir_overlap.load_artifact(result["candidate"]))
    recorded_owner = levir_overlap.mask(levir_overlap.load_artifact(result["ownership"]), maximum=len(boxes)-1)
    if (not np.array_equal(candidate, recorded_candidate) or not np.array_equal(owner, recorded_owner)
            or any(window["selected_pixels"] != int((owner == i).sum()) for i, window in enumerate(windows))):
        raise ValueError("Candidate pixels or ownership do not match the fixed center rule")
    return dict(**result, source=receipt, added=int(((original == 0) & (candidate == 1)).sum()),
                removed=int(((original == 1) & (candidate == 0)).sum()))


def run(review, pair, selected, aligned):
    facts = review.facts
    keep = dict(decision="retained_initial")
    expected = facts.get("overlap_inputs")
    if not expected or pair != facts["inputs"]:
        facts["overlap_review"] = dict(keep, reason="not_original_ordered_inputs")
        return selected
    try:
        if expected != native_grid_review.fingerprints(pair):
            raise ValueError("Inputs differ from the pre-inference fingerprints")
    except (OSError, ValueError) as exc:
        facts["overlap_review"] = dict(keep, reason=str(exc))
        return selected
    receipt = facts.get("native_grid_verification")
    if receipt is None and aligned.get("status") == "aligned":
        review.optional_tool = native_grid_review.TOOL
        receipt = yield native_grid_review.TOOL, pair
        review.optional_tool = None
        facts["native_grid_verification"] = receipt
    if not native_grid_review.verified_source(receipt, expected) or receipt["source"]["dataset"] != "levir_cd_plus":
        facts["overlap_review"] = dict(keep, reason="verified_levir_native_parent_unavailable")
        return selected
    review.optional_tool = levir_overlap.TOOL
    result = yield levir_overlap.TOOL, dict(image_before=pair["before"], image_after=pair["after"],
                                           source=receipt, initial_mask=selected,
                                           initial_sha256=facts["initial_mask_sha256"])
    review.optional_tool = None
    try:
        evidence = audit(receipt, pair, selected, facts["initial_mask_sha256"], result)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        facts["overlap_review"] = dict(keep, reason=str(exc))
        return selected
    changed = evidence["added"] + evidence["removed"]
    evidence["decision"] = "selected_candidate" if changed else "identical_to_initial"
    facts["overlap_review"] = evidence
    return evidence["candidate"]["path"] if changed else selected
