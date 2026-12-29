import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from deployment import write_deployment


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source = Path(os.environ["SCENE_SOURCE_ROOT"]).resolve()
        self.settings = dict(source=str(self.source), checkpoint_root=str(self.root), work_root=str(self.root),
                             python=sys.executable)
        sys.path.insert(0, str(self.source))
        self.addCleanup(sys.path.remove, str(self.source))
        from mcp_services.cross_scene.buildings import _pin
        from agent_framework.domain_registry import building_specs
        pins = {spec[key]: spec["sha256"] for spec in building_specs().values()
                for key in ("file", "fallback") if key in spec}

        def pin(path):
            path = Path(path)
            if path.is_file():
                return _pin(path)
            for relative, digest in pins.items():
                if path.as_posix().endswith("/" + relative):
                    return {"path": str(path), "sha256": digest}
            return _pin(path)

        # Keep upstream service checks live. Only substitute the absent model files.
        self.enterContext(patch("mcp_services.cross_scene.buildings._pin", side_effect=pin))

    @patch("bind.checked_weight", side_effect=lambda root, record: root / record["path"])
    def test_writes_rgb_specialist_and_extra_services(self, check):
        extra = self.root / "extra.json"
        binding = {"command": sys.executable, "args": ["-m", "building"]}
        extra.write_text(json.dumps({"mcpServers": {"building": binding}}), encoding="utf-8")
        deployment = json.loads(write_deployment(self.settings, self.root, [extra]).read_bytes())

        from agent_framework.mcp_bridge import load_services
        from mcp_services.cross_scene.bindings import RGB_SERVICES, rgb_services
        from mcp_services.cross_scene.profiles import MODELS

        models = json.loads((self.source / "configs/registry/models.json").read_bytes())
        from agent_framework.scene_detector import REGISTERED_TOOLS
        specialists = {models[key]["service"] for key in MODELS.values() if key != "R057"}
        services = load_services(Path(deployment["config"]))
        self.assertEqual(set(services), specialists.union(*RGB_SERVICES.values(), REGISTERED_TOOLS,
                                                         {"building", "scene_review"}))
        self.assertEqual(set(deployment["building_backends"]), set(REGISTERED_TOOLS))
        self.assertEqual(len(deployment["building_backends"]), 7)
        self.assertNotIn("sar_flood", services)
        self.assertNotIn("building_registration", deployment)
        self.assertNotIn("building_priority", deployment)
        ddpm = services["ddpm_cd"]["env"]
        self.assertTrue(ddpm["RS_WEIGHT_PATH"].endswith("cd-levir-50-100-400-best_cd_model_gen.pth"))
        self.assertTrue(ddpm["RS_DIFFUSION_PATH"].endswith("diffusion-model-I190000_E97_gen.pth"))
        self.assertNotEqual(services["changeformer_levir"]["env"]["RS_WEIGHT_PATH"],
                            services["changeformer_dsifn"]["env"]["RS_WEIGHT_PATH"])
        self.assertEqual(services["building"], binding)
        self.assertNotIn("confirm_alignment", deployment)
        self.assertNotIn("RS_WEIGHT_PATH", services["multidomain"]["env"])
        self.assertEqual(services["multidomain"]["args"][-4:],
                         [str(HERE / "deployment.py"), "multidomain", str(self.source), str(self.root)])
        self.assertEqual(check.call_count, 15)  # 14 general files plus the second DDPM component
        rgb = rgb_services(deployment["config"], deployment["selector_python"], deployment["checkpoint_root"])
        self.assertEqual(rgb["domain_review"]["env"]["RS_CHECKPOINT_ROOT"], str(self.root))

    @patch("bind.checked_weight", side_effect=ValueError("invalid weight"))
    def test_bad_weight_prevents_publication(self, _check):
        with self.assertRaisesRegex(ValueError, "invalid weight"):
            write_deployment(self.settings, self.root, [])
        self.assertFalse((self.root / "services.json").exists())

    @patch("bind.checked_weight", side_effect=lambda root, record: root / record["path"])
    def test_reject_mismatched_building_entry_pin(self, _check):
        entry = self.source / "mcp_services/bit/server.py"
        service = dict(command=sys.executable, args=[str(entry)], cwd=str(self.source),
                       entry_sha256="0" * 64)
        extra = self.root / "extra.json"
        extra.write_text(json.dumps({"mcpServers": {"bit": service}}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "entry_sha256 does not match"):
            write_deployment(self.settings, self.root, [extra])
        self.assertFalse((self.root / "deployment.json").exists())

    @patch("bind.checked_weight", side_effect=lambda root, record: root / record["path"])
    def test_reject_retired_service_and_policy(self, _check):
        extra = self.root / "extra.json"
        extra.write_text(json.dumps({"mcpServers": {"sar_flood": {"command": sys.executable}}}),
                         encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Unavailable"):
            write_deployment(self.settings, self.root, [extra])
        for opts in ({"policy_by_profile": {"new_flood": "old.json"}},
                     {"approved_bundled_policies": ["new_flood"]}):
            with self.assertRaises(ValueError):
                write_deployment({**self.settings, **opts}, self.root, [])

    @patch("bind.checked_weight", side_effect=lambda root, record: root / record["path"])
    def test_approve_only_named_policies(self, _check):
        self.settings["approved_bundled_policies"] = ["open"]
        self.settings["policy_by_profile"] = {"distance": {"distance_threshold_m": 0.3}}
        output = json.loads(write_deployment(self.settings, self.root, []).read_bytes())
        self.assertEqual(set(output["policy_by_profile"]), {"open", "distance"})
        self.assertTrue(Path(output["policy_by_profile"]["open"]).is_file())
        for key in ("open", "online", "hls_burn"):
            with self.subTest(profile=key), self.assertRaises(ValueError):
                write_deployment({**self.settings, "policy_by_profile": {key: {}}}, self.root, [])

    @patch("bind.checked_weight", side_effect=lambda root, record: root / record["path"])
    def test_policy_files_and_weight_roots(self, _check):
        settings = {**self.settings, "approved_bundled_policies": [
            "open", "landslide", "historical", "dnbr", "urban", "hyperspectral",
            "significance", "sar_pair", "online", "damage", "crop_probabilities"]}
        custom = self.root / "alternate"
        custom.mkdir()

        def generate():
            return json.loads(write_deployment(settings, self.root, []).read_bytes())

        with patch.dict(os.environ, {"RSPI_MCP_WEIGHTS_DIR": str(custom)}):
            output = generate()
            self.assertEqual(output["checkpoint_root"], str(self.root))
            self.assertEqual(len(output["policy_by_profile"]), 11)
            del settings["checkpoint_root"]
            self.assertEqual(generate()["checkpoint_root"], str(custom))
            del os.environ["RSPI_MCP_WEIGHTS_DIR"]
            self.assertEqual(generate()["checkpoint_root"], str(HERE / "weights"))
            invalid = self.root / "empty.json"
            invalid.write_text("[]", encoding="utf-8")
            settings["policy_by_profile"] = {"distance": str(invalid)}
            with self.assertRaisesRegex(ValueError, "JSON policy object"):
                generate()

    @patch("bind.checked_weight", side_effect=lambda root, record: root / record["path"])
    def test_optional_mac_verification_is_scoped_to_m3c2(self, _check):
        audit = self.root / "native.json"
        self.settings.update(cloudcompare=sys.executable, m3c2_mac_verification=str(audit))
        with patch("deployment.platform.system", return_value="Darwin"), \
                patch("deployment.platform.machine", return_value="arm64"):
            audit.write_text('{"native_smoke_passed":true,"platform":"Darwin-x86_64"}')
            with self.assertRaisesRegex(ValueError, "smoke verification"):
                write_deployment(self.settings, self.root, [])
            audit.write_text('{"native_smoke_passed":true,"platform":"Darwin-arm64"}')
            write_deployment(self.settings, self.root, [])
            servers = json.loads((self.root / "services.json").read_bytes())["mcpServers"]
            key = "RS_M3C2_MAC_VERIFICATION"
            self.assertEqual(servers["m3c2"]["env"][key], str(audit))
            self.assertTrue(all(key not in entry.get("env", {}) for name, entry in servers.items() if name != "m3c2"))
            del self.settings["cloudcompare"]
            with self.assertRaisesRegex(ValueError, "cloudcompare executable"):
                write_deployment(self.settings, self.root, [])
