import unittest

from agent_framework.domain_registry import BUILDING
from agent_framework.scene_routing import build_routing_context


LEVIR = "rs_tinycd_detect_buildings"
WHU = "rs_tinycd_whu_detect_buildings"
DEPLOYED = {tool: (BUILDING[tool]["sha256"],) for tool in (LEVIR, WHU)}


class SceneRoutingTests(unittest.TestCase):
    def test_known_source_filters_without_inventing_a_reference(self):
        context = build_routing_context(
            [WHU, LEVIR], DEPLOYED, dataset_id="LEVIR-CD", dataset_source="verified", filter_to_domain=True,
        )
        self.assertEqual(context["candidate_tools"], [LEVIR])
        self.assertEqual([row["domain_relation"] for row in context["candidates"]],
                         ["no_domain_evidence", "training_domain"])
        self.assertEqual(context["candidates"][1]["checkpoint_hashes"], list(DEPLOYED[LEVIR]))
        self.assertEqual(context["candidates"][1]["reference_evidence"], [])

    def test_wrong_hint_and_withheld_domain_keep_the_pool(self):
        for dataset_id, source in [("WHU-CD", "declared"), (None, "unknown"), ("LEVIR-CD", "unknown")]:
            with self.subTest(source=source):
                context = build_routing_context([WHU, LEVIR], DEPLOYED, dataset_id=dataset_id,
                                                dataset_source=source, filter_to_domain=True)
                self.assertFalse(context["filter_applied"])
                self.assertEqual(context["candidate_tools"], [WHU, LEVIR])
                self.assertEqual([row["domain_relation"] for row in context["candidates"]], ["unknown", "unknown"])
                self.assertEqual(context["dataset_id"], "whu" if source == "declared" else None)

    def test_opt_in_and_compatible_input_limit(self):
        for dataset_id in ("LEVIR-CD+", "S2Looking", "FOTBCD", "BANDON", "EGY-BCD"):
            with self.subTest(dataset_id=dataset_id):
                kwargs = {"dataset_id": dataset_id, "dataset_source": "verified"}
                self.assertEqual(build_routing_context([LEVIR, WHU], DEPLOYED, **kwargs)["candidate_tools"],
                                 [LEVIR, WHU])
                self.assertEqual(build_routing_context([LEVIR, WHU], DEPLOYED, filter_to_domain=True,
                                                       **kwargs)["candidate_tools"], [])
        self.assertEqual(build_routing_context([WHU], DEPLOYED, dataset_id="levir", dataset_source="verified",
                                               filter_to_domain=True)["candidate_tools"], [])

    def test_an_unbound_checkpoint_loses_training_and_measurement_claims(self):
        context = build_routing_context([LEVIR, WHU], {LEVIR: DEPLOYED[WHU]}, dataset_id="levir-mci",
                                        dataset_source="verified", filter_to_domain=True)
        self.assertEqual(context["candidate_tools"], [])
        for row in context["candidates"]:
            self.assertFalse(row["deployment_verified"])
            self.assertEqual(row["checkpoint_hashes"], [])
            self.assertIsNone(row["training_dataset_id"])
            self.assertEqual(row["reference_evidence"], [])

    def test_only_frozen_matching_reference_can_extend_domain_scope(self):
        compatible = build_routing_context([WHU, LEVIR], DEPLOYED, dataset_id="levir-mci",
                                           dataset_source="verified", filter_to_domain=True)
        self.assertEqual(compatible["candidate_tools"], [WHU, LEVIR])
        for row in compatible["candidates"]:
            self.assertEqual(row["domain_relation"], "evaluated_domain")
            self.assertGreaterEqual(row["reference_evidence"][0]["sample_count"], 8)
        below_reference_floor = build_routing_context([WHU, LEVIR], DEPLOYED, dataset_id="valaiscd",
                                                     dataset_source="verified", filter_to_domain=True)
        self.assertEqual(below_reference_floor["candidate_tools"], [])
        self.assertTrue(all(row["reference_evidence"] for row in below_reference_floor["candidates"]))

    def test_verified_source_requires_domain(self):
        with self.assertRaisesRegex(ValueError, "requires a dataset_id"):
            build_routing_context([LEVIR], DEPLOYED, dataset_source="verified")


if __name__ == "__main__":
    unittest.main()
