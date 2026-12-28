import unittest
from agent_framework.alert_notification import notification_plan


class LocalNotificationTests(unittest.TestCase):
    def setUp(self):
        self.receipt = dict(status="delivered", reason_code="required_artifacts_verified", task_id="T05",
                            operation="detect", requirement="standard", priority="balanced", delivery_count=1,
                            suppress_auto_alert=True, original_mask_preserved=True, change_confirmed=False,
                            alert_action="verify_before_alert")

    def plan(self, **updates):
        return notification_plan(dict(self.receipt, **updates), changed_pixels=576, total_pixels=65536)

    def test_deferral_keeps_visible_candidate(self):
        for priority in ("balanced", "precision"):
            advice = self.plan(priority=priority)
            self.assertTrue(advice["candidate"])
            self.assertFalse(advice["auto_alert"])
            self.assertFalse(advice["change_confirmed"])
            self.assertEqual(advice["lane"], "verify_before_alert")

    def test_delivery_and_status_are_not_overridden(self):
        for k, values in {"status": ("needs_review", "failed", "needs_input", "unsupported"),
                          "reason_code": (None, "other"), "operation": ("update", "query"),
                          "requirement": ("point", "caption"), "delivery_count": (True, 0, 2, 1.0)}.items():
            for v in values:
                entry = self.plan(**{k: v})
                self.assertFalse(entry["candidate"])
                self.assertEqual(entry["lane"], "workflow")
        for area in [False, -1, 0, 1.0, 65536, 66000]:
            decision = notification_plan(self.receipt, changed_pixels=area, total_pixels=65536)
            self.assertFalse(decision["candidate"])

    def test_no_unintended_suppression(self):
        for key, values in {"task_id": ("T02", "T03", "T04", "T06", None),
                           "alert_action": ("flag_as_uncertain", "evidence_unavailable", "/private", None),
                           "suppress_auto_alert": (False, 1, [], None, "true"),
                           "change_confirmed": (True, None, "false"),
                           "priority": ("recall", "speed", None),
                           "original_mask_preserved": (False, None, 1)}.items():
            for v in values:
                advice = self.plan(**{key: v})
                self.assertTrue(advice["auto_alert"])
                self.assertFalse(advice["change_confirmed"])
                self.assertNotIn("/private", str(advice))
        actual = notification_plan(self.receipt, changed_pixels=32, total_pixels=512*512)
        self.assertTrue(actual["auto_alert"])

    def test_empty_advice_preserves_existing_notifications(self):
        for name in ("alert_action", "suppress_auto_alert", "original_mask_preserved", "change_confirmed"):
            del self.receipt[name]
        self.assertEqual(self.plan()["lane"], "original")
        self.assertTrue(self.plan()["auto_alert"])
