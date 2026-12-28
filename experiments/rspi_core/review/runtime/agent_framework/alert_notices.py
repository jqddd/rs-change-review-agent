"""Strict advisory-only notice handling for a trusted, validated host."""
from agent_framework.alert_notification import notification_plan


def advisory_plan(receipt, *, changed_pixels, total_pixels):
    """Production host policy. Never postpone any existing eligible notice."""
    plan = notification_plan(receipt, changed_pixels=changed_pixels, total_pixels=total_pixels)
    if plan["candidate"] and not plan["auto_alert"]:
        return dict(plan, auto_alert=True, lane="flag_as_uncertain",
                    note="候选存在疑点，仍保留即时提示。请在交付后核实。")
    return plan
