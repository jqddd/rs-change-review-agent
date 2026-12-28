"""Public, non-spatial advice for an already verified detector delivery.

This module is intentionally usable without any numerical or model dependencies.
A positive prediction is a candidate, never ground truth. No map is discarded.
"""
from __future__ import annotations

from agent_framework.alert_profile import MINIMUM

FOREST_SHA256 = "15e9b59706654d93990479078f5a1f2243617efa8891022643436856814c849c"
ROAD_SHA256 = "34c6926342c40fdd6d50b43d50257cb46cb6b61763448de9ee551828a64b3eb9"
_SUPPORTED = {
    "T05": ("rs_forestchat_detect_forest_changes", "forest_change", FOREST_SHA256),
    "T02": ("rs_mci_detect_roads", "road_change", ROAD_SHA256),
}
VERSION = f"candidate-evidence-20261226-level-{MINIMUM}"


def public_alert_fields(receipt, delivery, invocation):
    """Return literal flags only. Caller has already verified files, inputs and status."""
    task = receipt.get("task_id")
    if (type(task) is not str or task not in _SUPPORTED or receipt.get("status") != "delivered"
            or receipt.get("delivery_count") != 1 or receipt.get("operation") != "detect"
            or receipt.get("requirement") != "standard"):
        return {}
    tool, expected_domain, digest = _SUPPORTED[task]
    if (not isinstance(delivery, dict) or delivery.get("tool") != tool
            or not isinstance(invocation, dict) or invocation.get("ok") is not True
            or invocation.get("tool") != tool):
        return {}
    result = invocation.get("result")
    if not isinstance(result, dict):
        return {}
    provenance, diag = result.get("provenance"), result.get("diagnostics")
    if not isinstance(provenance, dict) or not isinstance(diag, dict):
        return {}
    count = diag.get("changed_pixels")
    if (diag.get("alert_policy") != VERSION or provenance.get("task") != expected_domain
            or provenance.get("weight_sha256") != digest or provenance.get("device") != "cpu"
            or type(count) is not int or type(diag.get("total_pixels")) is not int
            or diag["total_pixels"] != 65536 or not 0 < count < 65536):
        return {}
    flag = diag.get("alert_evidence")
    # A damaged service report must never turn a road observation into a deferral.
    if flag == "weak" and (task == "T02" or receipt.get("priority") not in ("balanced", "precision")):
        flag = "uncertain"
    if flag == "weak":
        return {"alert_action": "verify_before_alert", "suppress_auto_alert": True,
                "change_confirmed": False, "original_mask_preserved": True}
    if flag == "uncertain":
        return {"alert_action": "flag_as_uncertain", "change_confirmed": False,
                "original_mask_preserved": True}
    if flag == "unassessed":
        return {"alert_action": "evidence_unavailable", "original_mask_preserved": True}
    return {}
