"""Candidate filtering regressions for modalities, weights and evidence roles."""
from pathlib import Path
import unittest

from agent_framework.tool_selection import select_candidates


def model(key, tool, task, size=None, **updates):
    return {"model_id": key, "canonical_model_id": key, "algorithm": key,
            "operational_status": "callable", "tool_id": tool, "service": "fixture",
            "task_ids": [task], "native_size": size, "checkpoint_files": [],
            "input_schema": {"properties": {"image_before": {}, "image_after": {}}},
            "capabilities": {}, "local_evaluations": [], **updates}


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.profile = {"compatible_rgb_pair": True, "before": {"size": [256, 256]},
                        "alignment": {"status": "aligned"}}

    def test_same_task_native_size_and_discovered_tools_are_required(self):
        registry = {"models": {"R001": model("R001", "small", "T01", [256, 256]),
                               "R028": model("R028", "large", "T01", [1024, 1024]),
                               "R002": model("R002", "absent", "T01", [256, 256])}}
        result = select_candidates("T01", ["small", "large"], profile=self.profile, registry=registry)
        self.assertEqual(result["compatible_tools"], ["small"])
        self.assertEqual([c["status"] for c in result["candidates"]], ["precheck_passed", "incompatible", "unavailable"])

    def test_sar_manifest_cannot_be_replaced_with_rgb_pair(self):
        registry = {"models": {"A_SAR_GENERAL": model("A_SAR_GENERAL", "sar", "T12", input_schema={})}}
        result = select_candidates("T12", ["sar"], profile=self.profile, registry=registry)
        self.assertFalse(result["compatible_tools"])
        self.assertIn("analysis manifest", result["candidates"][0]["reasons"][0])

    def test_missing_landslide_terrain_is_reported(self):
        registry = {"models": {"R063": model("R063", "bbunet", "T10", input_schema={})}}
        manifest = {"task": "new_landslide_bbunet", "sensor": "Sentinel-2"}
        result = select_candidates("T10", ["bbunet"], manifest=manifest, manifest_path=Path("unused.json"), registry=registry)
        self.assertEqual(result["decision"], "needs_input")
        self.assertIn("terrain.elevation", result["candidates"][0]["missing_conditions"])

    def test_blocked_model_cannot_be_admitted(self):
        registry = {"models": {"R064": model("R064", "landslide", "T10", operational_status="blocked_missing_checkpoint")}}
        result = select_candidates("T10", ["landslide"], profile=self.profile, registry=registry)
        self.assertEqual(result["candidates"][0]["status"], "blocked")
        self.assertFalse(result["compatible_tools"])

    def test_only_exact_reference_role_can_support_a_recommendation(self):
        evaluations = [dict(evaluation_id="test", dataset_id="whu", subset_role="evaluation",
                            eligible_for_routing=True, weight_binding="exact_hash", checkpoint_id="current"),
                       dict(evaluation_id="wrong-weight", dataset_id="whu", subset_role="routing_reference",
                            eligible_for_routing=True, weight_binding="exact_hash", checkpoint_id="previous"),
                       dict(evaluation_id="reference", dataset_id="whu", subset_role="routing_reference",
                            eligible_for_routing=True, weight_binding="exact_hash", checkpoint_id="current")]
        registry = {"models": {"R001": model("R001", "small", "T01", [256, 256],
                              checkpoint_id="current", local_evaluations=evaluations)}}
        result = select_candidates("T01", ["small"], profile=self.profile, dataset_id="whu", registry=registry)
        row = result["candidates"][0]
        self.assertEqual([e["evaluation_id"] for e in row["reference_evidence"]], ["reference"])
        self.assertIsNone(result["recommended_tool"])

    def test_missing_or_changed_weight_is_rejected(self):
        registry = {"models": {"R001": model("R001", "small", "T01", [256, 256],
                              checkpoint_files=[{"path": "missing/weight.pt", "sha256": "old"}])}}
        result = select_candidates("T01", ["small"], profile=self.profile, registry=registry)
        self.assertEqual(result["candidates"][0]["status"], "unavailable")

    def test_update_requires_existing_state(self):
        registry = {"models": {"R048": model("R048", "initialize", "T07", input_schema={})}}
        result = select_candidates("T07", ["rs_sccd_update_monitor"], operation="update", registry=registry)
        self.assertEqual(result["candidates"][0]["tool"], "rs_sccd_update_monitor")
        self.assertIn("existing state_path for S-CCD update", result["candidates"][0]["missing_conditions"])

    def test_unknown_task_is_an_actionable_error(self):
        with self.assertRaisesRegex(ValueError, "T01 through T18"):
            select_candidates("T99", [], registry={"models": {}})

    def test_misalignment_blocks_rgb_inference(self):
        registry = {"models": {"R001": model("R001", "small", "T01", [256, 256])}}
        self.profile["alignment"]["status"] = "misaligned"
        result = select_candidates("T01", ["small"], profile=self.profile, registry=registry)
        self.assertFalse(result["compatible_tools"])
