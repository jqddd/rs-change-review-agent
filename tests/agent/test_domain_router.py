import unittest
from unittest.mock import patch

from agent_framework.domain_registry import BUILDING, route_building


class DomainRouterTests(unittest.TestCase):
    def setUp(self):
        self.tools = list(BUILDING)
        self.profile = {"compatible_rgb_pair": True, "before": {"size": [256, 256]},
                        "alignment": {"status": "aligned"}}

    def row(self, tool, f1=.8, **fields):
        result = {"tool": tool, "dataset_id": "levir-mci", "checkpoint_sha256": "test",
                  "task": "building_change", "subset_role": "routing_reference",
                  "sample_count": 12, "protocol_id": "same", "metrics": {"f1": f1}}
        return dict(result, **fields)

    @patch("agent_framework.domain_registry.approved_weights", return_value="test")
    def test_measured_best_requires_same_domain_weights_and_protocol(self, _):
        first, second, _large = self.tools
        rows = [self.row(first, .8), self.row(second, .9, checkpoint_sha256="wrong")]
        selected = route_building(self.profile, "levir-mci", self.tools, evidence=rows)
        self.assertEqual(selected["primary"]["tool"], first)
        self.assertIsNone(selected["secondary"])
        rows[1] = self.row(second, .9, protocol_id="different")
        self.assertIsNone(route_building(self.profile, "levir-mci", self.tools, evidence=rows)["primary"])

    @patch("agent_framework.domain_registry.approved_weights", return_value="test")
    def test_known_misalignment_and_unknown_dataset_block_automation(self, _):
        rows = [self.row(self.tools[0])]
        orphan = route_building(self.profile, None, self.tools, evidence=rows)
        self.assertIsNone(orphan["primary"])
        shifted = dict(self.profile, alignment={"status": "misaligned"})
        result = route_building(shifted, "levir-mci", self.tools, allow_trial=True, evidence=rows)
        self.assertIsNone(result["primary"])

    @patch("agent_framework.domain_registry.approved_weights", return_value="test")
    def test_weak_measured_models_do_not_pass_gate_or_become_fallback(self, _):
        first, second, _large = self.tools
        evidence = [self.row(first, .04), self.row(second, .15)]
        result = route_building(self.profile, "levir-mci", self.tools, allow_trial=True, evidence=evidence)
        self.assertEqual(result["decision"], "manual_review")
        self.assertEqual(result["reason"], "reference_f1_below_acceptance_floor")
        self.assertIsNone(result["primary"])
        evidence[0] = self.row(first, .8)
        result = route_building(self.profile, "levir-mci", self.tools, evidence=evidence)
        self.assertEqual(result["primary"]["tool"], first)
        self.assertIsNone(result["secondary"])

    @patch("agent_framework.domain_registry.approved_weights", return_value="test")
    def test_trial_only_uses_discovered_native_grid_compatible_candidate(self, _):
        levir, whu, changer = self.tools
        result = route_building(self.profile, "s2looking", [changer], allow_trial=True, evidence=[])
        self.assertIsNone(result["primary"])
        result = route_building(self.profile, "whu", [levir, whu], allow_trial=True, evidence=[])
        self.assertEqual(result["primary"]["tool"], whu)
        self.assertEqual(result["decision"], "provisional_trial")
