from dataclasses import replace
import unittest

from agent_framework.scene_status import DeliveryReceipt, MaskScope, evaluate_scene_status


class SceneStatusTests(unittest.TestCase):
    def setUp(self):
        self.scope = MaskScope("request-1", "attempt-1", "ordered-pair-and-grid", "mask", "support")
        self.full = DeliveryReceipt(self.scope, "strict_full")

    def evaluate(self, **kwargs):
        return evaluate_scene_status("request-1", "attempt-1", **kwargs)

    def test_conversation_finish_does_not_create_business_evidence(self):
        status = self.evaluate(conversation="finished")
        self.assertEqual(status.conversation, "finished")
        self.assertEqual(status.business, "no_result")
        self.assertFalse(status.has_candidate)

    def test_historical_prediction_without_bound_receipts_is_candidate_only(self):
        status = self.evaluate(conversation="unknown", candidate_observed=True, statistics=self.scope)
        self.assertEqual(status.business, "candidate_only")
        self.assertFalse(status.statistics_verified)

    def test_workflow_stages_are_independent_of_conversation(self):
        cases = (
            ({}, "candidate_only", False, False),
            ({"review": self.scope}, "reviewed", True, False),
            ({"statistics": self.scope}, "candidate_only", False, True),
            ({"review": self.scope, "statistics": self.scope}, "statistics_ready", True, True),
        )
        for evidence, business, reviewed, counted in cases:
            with self.subTest(business=business, counted=counted):
                status = self.evaluate(conversation="running", candidate=self.scope, **evidence)
                self.assertEqual(status.conversation, "running")
                self.assertEqual(status.business, business)
                self.assertEqual((status.review_verified, status.statistics_verified), (reviewed, counted))

    def test_delivery_requires_eligibility_and_observed_publication_of_same_kind(self):
        for kind in ("strict_full", "strict_partial", "authorized_estimate"):
            receipt = DeliveryReceipt(self.scope, kind)
            with self.subTest(kind=kind):
                evidence = dict(candidate=self.scope, review=self.scope, statistics=self.scope)
                self.assertEqual(self.evaluate(**evidence, eligibility=receipt).business, "statistics_ready")
                status = self.evaluate(**evidence, publication=receipt)
                self.assertEqual(status.business, "statistics_ready")
                self.assertTrue(status.publication_observed)
                status = self.evaluate(**evidence, eligibility=receipt, publication=receipt)
                self.assertEqual(status.business, kind)
        status = self.evaluate(
            candidate=self.scope, review=self.scope, statistics=self.scope, eligibility=self.full,
            publication=DeliveryReceipt(self.scope, "authorized_estimate"),
        )
        self.assertEqual(status.business, "statistics_ready")

    def test_mixed_request_attempt_input_mask_or_support_cannot_pass_checks(self):
        for field in ("request_id", "attempt_id", "input_grid_id", "mask_id", "valid_support_id"):
            other = replace(self.scope, **{field: "different"})
            with self.subTest(field=field):
                status = self.evaluate(
                    candidate=self.scope, review=other, statistics=other,
                    eligibility=self.full, publication=self.full,
                )
                self.assertEqual(status.business, "candidate_only")
                self.assertTrue(status.publication_observed)
                self.assertFalse(status.review_verified)
                self.assertFalse(status.statistics_verified)
        receipt = DeliveryReceipt(replace(self.scope, valid_support_id=" "), "strict_full")
        status = self.evaluate(
            candidate=receipt.scope, review=receipt.scope, statistics=receipt.scope,
            eligibility=receipt, publication=receipt,
        )
        self.assertEqual(status.business, "no_result")
        self.assertTrue(status.publication_observed)

    def test_unbound_publication_is_visible_without_qualifying(self):
        status = self.evaluate(
            candidate=self.scope, review=self.scope, statistics=self.scope,
            eligibility=self.full, publication_observed=True,
        )
        self.assertEqual(status.business, "statistics_ready")
        self.assertTrue(status.publication_observed)

    def test_terminal_diagnosis_and_failure_do_not_erase_candidate(self):
        evidence = dict(
            candidate=self.scope, review=self.scope, statistics=self.scope,
            eligibility=self.full, publication=self.full,
        )
        for terminal in ("diagnosis", "technical_failure"):
            with self.subTest(terminal=terminal):
                status = self.evaluate(**evidence, **{terminal: True})
                self.assertEqual(status.business, terminal)
                self.assertTrue(status.has_candidate)
                self.assertTrue(status.publication_observed)


if __name__ == "__main__":
    unittest.main()
