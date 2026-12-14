"""Regressions for exact-weight identity, test isolation and published registry loading."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent_framework.domain_registry import load_registry
from scripts.build_dataset_model_registry import checkpoint_matches, validate


class PublishedRegistryTests(unittest.TestCase):
    def test_checkpoint_bundle_requires_all_files(self):
        model = {"checkpoint_files": [{"sha256": "diffusion"}, {"sha256": "head"}]}
        self.assertTrue(checkpoint_matches(model, {"head", "diffusion"}))
        self.assertFalse(checkpoint_matches(model, {"head"}))
        self.assertFalse(checkpoint_matches(model, {"head", "other"}))
        self.assertFalse(checkpoint_matches({"checkpoint_files": []}, set()))

    def test_held_out_scores_cannot_become_routing_reference(self):
        entry = {"evaluation_id": "test", "path": "evidence.json", "sha256": "same",
                 "subset_role": "evaluation", "eligible_for_routing": True}
        registry = {"datasets": {}, "models": {}, "relationships": [], "evaluations": {"test": entry}}
        with patch("scripts.build_dataset_model_registry.fingerprint", return_value="same"):
            with self.assertRaisesRegex(ValueError, "Test evaluation"):
                validate(registry)

    def test_published_registry_is_loaded_and_tampering_is_rejected(self):
        temporary_root = Path(__file__).resolve().parents[2] / "work/mcp-temp"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as tmp:
            root = Path(tmp)
            files = {
                "datasets": {"fixture": {"id": "fixture", "name": "Fixture", "tasks": ["T06"]}},
                "models": {"fixture": {"model_id": "fixture", "local_evaluations": [{"evaluation_id": "frozen-test"}]}},
                "relationships": [], "evaluations": {},
            }
            hashes = {}
            for name, data in files.items():
                payload = json.dumps(data).encode()
                (root / f"{name}.json").write_bytes(payload)
                hashes[f"{name}.json"] = hashlib.sha256(payload).hexdigest()
            (root / "manifest.json").write_text(json.dumps({"files": hashes}))
            with patch("agent_framework.domain_registry.PUBLISHED", root), patch("agent_framework.domain_registry.approved_weights", return_value=None):
                registry = load_registry()
                self.assertIn("fixture", registry["datasets"])
                self.assertEqual(registry["models"]["fixture"]["local_evaluations"][0]["evaluation_id"], "frozen-test")
                (root / "models.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    load_registry()

    def test_relationships_require_both_endpoints(self):
        registry = {"datasets": {}, "models": {}, "evaluations": {},
                    "relationships": [{"model_id": "missing", "dataset_id": "missing"}]}
        with self.assertRaisesRegex(ValueError, "Dangling"):
            validate(registry)
