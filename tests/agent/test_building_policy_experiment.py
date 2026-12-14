"""Regression checks for reference identity and experiment replay boundaries."""
import hashlib
from pathlib import Path
import tempfile
import json
import unittest
from unittest.mock import patch

from agent_framework.building_policy_experiment import PredictionReplay, parse_decision, evaluate_llm
from agent_framework.domain_registry import ROOT, route_building


class BuildingPolicyExperimentTests(unittest.TestCase):
    def test_llm_receives_actual_upstream_gate_and_fixed_output_directory(self):
        sample = dict(self.sample, role="evaluation")
        study = {"samples": [sample], "llm_model": "fixture", "scope": "fixture", "reference_f1_floor": 0.0,
                 "llm_max_calls": 4, "llm_max_turns": 6, "secondary_budget": 1}
        (self.root / "study.json").write_text(json.dumps(study), encoding="utf-8")
        profile = {("fixture", "one"): {"profile": {"compatible_rgb_pair": True, "before": {"size": [256, 256]},
                    "alignment": {"status": "unknown"}}, "route": {"candidates": []}, "seconds": 0}}

        def fake_run(*args, **kwargs):
            self.assertIn('参考F1至少0.0', args[0])
            context = json.loads(kwargs["context"])
            self.assertTrue(context["upstream_input_checks"]["shared_gate_passed"])
            self.assertEqual(context["upstream_input_checks"]["native_size"], [256, 256])
            self.assertTrue(Path(context["fixed_output_directory"]).is_absolute())
            return {"status": "completed", "response": '{"status":"manual_review","selected_tool":null,"reason":"fixture"}'}

        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "fixture-key"}), patch(
                "agent_framework.lagent_agent.DeepSeekChat"), patch("agent_framework.lagent_agent.run_agent", side_effect=fake_run):
            summary, rows = evaluate_llm(study, {}, [], profile, self.root, {})
        self.assertEqual(len(rows), 1)
        self.assertEqual(summary["cases"][0]["execution_status"], "completed")

    def test_json_prefix_allows_the_required_path_explanation(self):
        decision, mode = parse_decision('{"status":"candidate_ready","selected_tool":"rs_example","reason":"ok"}\nMask path follows.')
        self.assertEqual(decision["selected_tool"], "rs_example")
        self.assertEqual(mode, "json_prefix_with_explanation")

    def test_windows_paths_in_explanation_preserve_explicit_control_fields(self):
        decision, mode = parse_decision(r'{"status":"manual_review","selected_tool":null,"reason":"D:\AIProjects\mask.png"}')
        self.assertEqual(decision["status"], "manual_review")
        self.assertIsNone(decision["selected_tool"])
        self.assertEqual(mode, "recovered_fields_from_malformed_explanation")

    def test_unstructured_or_ambiguous_decisions_are_rejected(self):
        for text in ('I recommend rs_example', '{"status":"maybe","selected_tool":"rs_example"}',
                     '{"status":"candidate_ready","selected_tool":null}',
                     'One {"status":"manual_review","selected_tool":null} Two {"status":"candidate_ready","selected_tool":"rs_example"}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_decision(text)

    def test_one_embedded_explicit_decision_is_read(self):
        result, mode = parse_decision('Alignment unknown.\n```json\n{"status":"manual_review","selected_tool":null,"reason":"review"}\n```')
        self.assertEqual(result["status"], "manual_review")
        self.assertEqual(mode, "json_embedded_in_explanation")

    def test_ddpm_reference_requires_both_checkpoint_components(self):
        tool = "rs_ddpm_cd_detect_buildings"
        spec = {"dataset": "levir", "size": [256, 256], "components": [{"sha256": "diff"}, {"sha256": "head"}]}
        row = {"tool": tool, "dataset_id": "levir-mci", "task": "building_change", "subset_role": "routing_reference",
               "checkpoint_sha256": "head", "sample_count": 24, "metrics": {"f1": .9}, "protocol_id": "frozen"}
        profile = {"compatible_rgb_pair": True, "before": {"size": [256, 256]}}
        with patch("agent_framework.domain_registry.building_specs", return_value={tool: spec}), patch(
                "agent_framework.domain_registry.approved_weights", return_value="head"):
            self.assertIsNone(route_building(profile, "levir-mci", [tool], evidence=[row])["primary"])
            row["checkpoint_components"] = ["head", "diff"]
            self.assertEqual(route_building(profile, "levir-mci", [tool], evidence=[row])["primary"]["tool"], tool)

    def setUp(self):
        parent = ROOT / "work/mcp-temp"
        parent.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        source = self.root / "verified-mask.png"
        # Replay treats these as immutable bytes; native PNG correctness is checked by the worker.
        source.write_bytes(b"unit-test-frozen-artifact")
        self.sample = {"dataset_id": "fixture", "id": "one", "files": {"before": str(self.root / "A.png"), "after": str(self.root / "B.png")}}
        self.row = {"mask": str(source), "mask_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "predicted_pixels": 20, "total_pixels": 65536}

    def replay(self, **updates):
        row = dict(self.row, **updates)
        return PredictionReplay({"secondary_budget": 1}, self.sample,
                                {"detector": {("fixture", "one"): row}}, ["detector"], self.root / "run", {})

    def arguments(self):
        return {"image_before": self.sample["files"]["before"], "image_after": self.sample["files"]["after"],
                "output_dir": str(self.root / "run/artifacts")}

    def test_replay_uses_verified_predictions_and_does_not_return_ground_truth(self):
        replay = self.replay(tp=100, fn=50)
        record = replay.invoke("detector", self.arguments())
        self.assertTrue(record["ok"])
        self.assertEqual(record["result"]["diagnostics"]["changed_pixels"], 20)
        self.assertNotIn("tp", record["result"]["diagnostics"])
        self.assertNotIn("fn", record["result"]["diagnostics"])

    def test_replay_rejects_different_image_pair(self):
        replay = self.replay()
        args = dict(self.arguments(), image_after=str(self.root / "other.png"))
        self.assertFalse(replay.invoke("detector", args)["ok"])

    def test_changed_frozen_prediction_is_rejected(self):
        replay = self.replay(mask_sha256="wrong")
        self.assertFalse(replay.invoke("detector", self.arguments())["ok"])

    def test_untriggered_second_model_is_rejected(self):
        replay = self.replay()
        self.assertTrue(replay.invoke("detector", self.arguments())["ok"])
        replay.predictions["backup"] = replay.predictions["detector"]
        record = replay.invoke("backup", self.arguments())
        self.assertFalse(record["ok"])
        self.assertIn("Secondary requires", record["error"])
