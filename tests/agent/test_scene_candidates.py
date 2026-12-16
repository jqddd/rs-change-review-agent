import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

from agent_framework.scene_candidates import building_candidates
from agent_framework.scene_geometry import bind_file, bind_pair, GeometryRoute
from mcp_services.scene_c.server import _visible


class CandidateTest(TestCase):
    def test_registry_and_visibility(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            image = root / "private.png"
            Image.new("RGB", (256, 256), "red").save(image)
            pair = bind_pair(image, image, target=(0, 0, 256, 256))
            from agent_framework.domain_registry import BUILDING, load_registry
            registry = load_registry()
            backends = {}
            specs = {}
            for tool, spec in BUILDING.items():
                if spec["service"] not in ("tinycd", "tinycd_whu"):
                    continue
                weight = root / spec["service"]
                weight.write_bytes(tool.encode())
                digest = bind_file(weight).sha256
                specs[tool] = dict(spec, sha256=digest)
                record = registry["models"][spec["model_id"]]
                record["checkpoint_files"][0]["sha256"] = digest
                record["local_evaluations"] = []
                backends[spec["service"]] = dict(tool=tool, domain=spec["dataset"],
                                                  checkpoint=str(weight), checkpoint_sha256=digest)
            profile = {"compatible_rgb_pair": True, "alignment": {"status": "unknown"}}
            for key in ("before", "after"):
                profile[key] = dict(sha256=pair.before.sha256, size=[256, 256],
                                    features={"brightness": 0.3, "secret": 42})
            def candidates(route=GeometryRoute.STRICT_FULL):
                return building_candidates(pair, "levir", backends, list(backends), route)
            with patch("agent_framework.scene_candidates.BUILDING", specs), \
                    patch("agent_framework.scene_candidates.load_registry", return_value=registry), \
                    patch("agent_framework.scene_candidates.profile_pair", return_value=profile):
                reply = candidates()
                self.assertEqual(set(reply["candidates"]), {"tinycd", "tinycd_whu"})
                visible = _visible(dict(outcome="incomplete", reason="target_eligible",
                                        backends=list(backends), **reply))
                self.assertFalse(visible["candidates"]["tinycd_whu"]["same_domain"])
                self.assertNotIn("secret", json.dumps(visible))
                self.assertNotIn("private.png", json.dumps(visible))
                self.assertEqual(list(candidates(GeometryRoute.AUTHORIZED_ESTIMATE)["candidates"]), ["tinycd"])
                backends["fotbcd_hybridsiam"] = dict(domain="levir", tool="fotbcd_detect_building_change")
                self.assertEqual(list(candidates(GeometryRoute.AUTHORIZED_ESTIMATE)["candidates"]), ["tinycd"])
                (root / "tinycd").write_bytes(b"changed")
                self.assertEqual(list(candidates()["candidates"]), ["tinycd_whu"])
                self.assertFalse(candidates(GeometryRoute.DIAGNOSIS)["candidates"])
