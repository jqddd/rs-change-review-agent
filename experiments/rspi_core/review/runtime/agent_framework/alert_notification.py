"""Pure downstream policy for trusted, artifact-verified RSPi receipts.

The caller must verify the local output and its original binary pixel count.
No paths, images, model scores, free text or application state are accepted here.
This function never sends a message or edits a detection product.
"""
from __future__ import annotations


def notification_plan(receipt, *, changed_pixels: int, total_pixels: int) -> dict:
    """Keep workflow status, candidate eligibility and auto-notification separate."""
    if (not isinstance(receipt, dict)
            or receipt.get("status") != "delivered"
            or receipt.get("reason_code") != "required_artifacts_verified"
            or type(receipt.get("delivery_count")) is not int or receipt["delivery_count"] != 1
            or receipt.get("operation") != "detect"
            or receipt.get("requirement") != "standard"
            or type(changed_pixels) is not int or type(total_pixels) is not int
            or not 0 < changed_pixels < total_pixels):
        return {"lane": "workflow", "candidate": False, "auto_alert": False,
                "note": "沿用原工作流状态。没有可自动提示的标准变化候选，不能据此判定无变化。"}

    def advice(lane, note):
        return {"lane": lane, "candidate": True, "auto_alert": lane != "verify_before_alert",
                "change_confirmed": False, "note": note}

    task = receipt.get("task_id")
    action = receipt.get("alert_action")
    valid = (task in ("T02", "T05") and total_pixels == 65536
             and receipt.get("original_mask_preserved") is True)
    if (valid and task == "T05" and action == "verify_before_alert"
            and receipt.get("priority") in ("balanced", "precision")
            and receipt.get("change_confirmed") is False
            and receipt.get("suppress_auto_alert") is True):
        return advice("verify_before_alert", "证据较弱，暂缓自动告警。原图已交付，核实后再决定是否告警。")
    if (valid and action == "flag_as_uncertain"
            and receipt.get("change_confirmed") is False):
        return advice("flag_as_uncertain", "这处变化有疑点，仍保留即时提示。请对照两期影像核实。")
    if valid and action == "evidence_unavailable":
        return advice("evidence_unavailable", "本次未完成附加复核，保留原候选提示。")
    return advice("original", "模型圈出了候选区域。请结合两期影像核实，勿视为现场确认。")
