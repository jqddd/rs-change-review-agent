"""The host accepts fixed evidence codes after successful artifact verification only."""

from copy import deepcopy
import unittest

from agent_framework.alert_evidence import (FOREST_SHA256, ROAD_SHA256, VERSION,
                                             public_alert_fields)
from agent_framework.scene_legacy import _public_result


class PublicEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tool = "rs_forestchat_detect_forest_changes"
        self.receipt = {"task_id": "T05", "operation": "detect", "requirement": "standard",
                        "status": "delivered", "delivery_count": 1, "priority": "balanced"}
        self.delivery = {"tool": self.tool, "artifacts": {"mask_label": "/private/m.png"}}
        self.stats = {"total_pixels": 65536, "changed_pixels": 29,
                      "alert_policy": VERSION, "alert_evidence": "weak"}
        self.provenance = {"weight_sha256": FOREST_SHA256, "task": "forest_change",
                           "device": "cpu", "inputs": {"source": "/private/data"}}
        self.call = {"tool": self.tool, "ok": True,
                     "result": {"diagnostics": self.stats, "provenance": self.provenance}}

    def public(self):
        return public_alert_fields(self.receipt, self.delivery, self.call)

    def test_weak_is_separate_from_delivery(self):
        snapshot = deepcopy(self.delivery)
        out = _public_result(self.receipt,
                             {"status": "completed", "calls": 2, "reason": "required_artifacts_verified",
                              "deliveries": [self.delivery], "estimate_only": True}, {self.tool}, [self.call])
        self.assertEqual(out["status"], "delivered")
        self.assertEqual(out["tool_calls"], 2)
        self.assertEqual(out["delivery_count"], 1)
        self.assertTrue(out["suppress_auto_alert"])
        self.assertFalse(out["change_confirmed"])
        self.assertTrue(out["original_mask_preserved"])
        self.assertFalse(out["geometry_verified"])
        self.assertEqual(out["alert_action"], "verify_before_alert")
        self.assertEqual(snapshot, self.delivery)
        self.assertNotIn("private", str(out))

    def test_recall_speed_or_unknown_preferences_cannot_block_a_hint(self):
        for value in ("recall", "speed", "other", None, 0):
            self.receipt["priority"] = value
            self.assertNotIn("suppress_auto_alert", self.public())
        self.receipt["priority"] = "precision"
        self.assertTrue(self.public()["suppress_auto_alert"])

    def test_unavailable_and_advisory_do_not_suppress(self):
        for flag, value in (("uncertain", "flag_as_uncertain"), ("unassessed", "evidence_unavailable")):
            self.stats["alert_evidence"] = flag
            self.assertEqual(self.public()["alert_action"], value)
            self.assertNotIn("suppress_auto_alert", self.public())

    def test_legacy_and_unknown_content_have_no_effect(self):
        for key, values in {"alert_policy": ["future", None], "alert_evidence": ["/private/x", "", 1, {}, True],
                            "total_pixels": [65536.0, 256, None],
                            "changed_pixels": [0, 65536, 65537, -1, True, 1.0, None]}.items():
            old = self.stats.pop(key)
            self.assertEqual(self.public(), {})
            for v in values:
                self.stats[key] = v
                self.assertEqual(self.public(), {})
            self.stats[key] = old

    def test_task_binding_and_receipt_checks(self):
        for target, key, values in (
            (self.receipt, "task_id", ["T01", "T02", "T04", "T06", None]),
            (self.receipt, "requirement", ["crop_transition", "caption"]),
            (self.receipt, "operation", ["update", "point"]),
            (self.receipt, "status", ["failed", "needs_input", "needs_review"]),
            (self.receipt, "delivery_count", [0, 2]),
            (self.delivery, "tool", ["other"]),
            (self.call, "tool", ["other"]), (self.call, "ok", [False, "yes", 1]),
            (self.provenance, "device", ["cuda:0"]),
            (self.provenance, "weight_sha256", [None, "0" * 64, ROAD_SHA256]),
            (self.provenance, "task", ["road_change"]),
        ):
            old = target[key]
            for v in values:
                target[key] = v
                self.assertEqual(self.public(), {}, (key, v))
            target[key] = old

    def test_uniform_and_failed_outputs_preserve_existing_status(self):
        for status in ("needs_review", "failed"):
            result = _public_result(dict(self.receipt, status="failed"),
                                    {"status": status, "calls": 2, "reason": "uniform_prediction",
                                     "deliveries": [self.delivery]}, {self.tool}, [self.call])
            self.assertNotIn("alert_action", result)
            self.assertNotIn("suppress_auto_alert", result)

    def test_road_is_bound_to_its_own_model(self):
        self.receipt["task_id"] = "T02"
        self.delivery["tool"] = self.call["tool"] = "rs_mci_detect_roads"
        self.provenance["task"] = "road_change"
        self.assertFalse(self.public())
        self.provenance["weight_sha256"] = ROAD_SHA256
        self.assertEqual(self.public()["alert_action"], "flag_as_uncertain")
        self.assertNotIn("suppress_auto_alert", self.public())
