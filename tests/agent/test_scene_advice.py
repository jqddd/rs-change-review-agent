from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch
import sys

from PIL import Image

from agent_framework.scene_session import SceneSession
from agent_framework.scene_advice import ModelAdvice, public_advice


class AdviceTest(IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.advice = ModelAdvice(dict(root=str(self.root), python=sys.executable,
                                       feature_manifest_sha256="a"*64))
        self.request = dict(before_sha256="b"*64, after_sha256="c"*64)

    def test_registered_or_verified_skip_similarity(self):
        with patch("agent_framework.scene_advice.lookup_fingerprints") as lookup, \
                patch.object(self.advice, "_similarity") as compare:
            lookup.return_value = []
            self.assertTrue(self.advice.describe(self.request, None, "levir", {})["registered"])
            lookup.return_value = [dict(dataset="LEVIR-CD", verified_files=True)]
            result = self.advice.describe(self.request, None, None, {})
            self.assertFalse(result["registered"])
            self.assertEqual(result["matches"], ["levir"])
            compare.assert_not_called()

    def test_index_only_and_conflict_use_similarity(self):
        with patch("agent_framework.scene_advice.lookup_fingerprints") as lookup, \
                patch.object(self.advice, "_similarity", return_value={"stats": []}) as compare:
            lookup.return_value = [dict(dataset="WHU-CD", verified_files=False)]
            self.assertEqual(self.advice.describe(self.request, None, None, {})["fingerprint"], "index_only")
            lookup.return_value.append(dict(dataset="LEVIR-CD", verified_files=True))
            self.assertEqual(self.advice.describe(self.request, None, None, {})["fingerprint"], "ambiguous")
            self.assertEqual(compare.call_count, 2)

    def test_missing_assets_no_private_fields(self):
        result = self.advice.describe(self.request, None, None, {})
        result.update(secret="secret", matches=["injected", "levir"])
        out = public_advice(result, [])
        self.assertEqual(out["fingerprint"], "unavailable")
        self.assertEqual(out["matches"], ["levir"])
        self.assertEqual(out["unavailable"], ["stats", "dino"])
        self.assertNotIn("secret", out)

    async def test_unregistered_selects_then_requires_strict_geometry(self):
        from agent_framework.scene_geometry import GeometryCheck, GeometryStatus, bind_file
        req = dict(id="new", intent="estimate_allowed", target=[0, 0, 256, 256],
                   manifest_sha256="e"*64, declared_source=None)
        for key, color in (("before", "red"), ("after", "green")):
            file = self.root / (key + ".png")
            Image.new("RGB", (256, 256), color).save(file)
            req[key] = str(file)
            req[key + "_sha256"] = sha256(file.read_bytes()).hexdigest()

        async def inspect(invoke, *, before, after, target, work):
            await invoke("scene_review", "rs_inspect_pair_grid", {})
            support = work / "support.png"
            Image.new("L", (256, 256), 1).save(support)
            return dict(before=before, after=after, support=support, valid_pixels=65536, pixel_grid_checked=True,
                        quality="normal", quality_usable=True, reason="ok", flags=[])

        async def invoke(*args):
            return {"isError": False}

        async def measure(invoke, *, pair, work):
            receipt = work / "receipt.json"
            receipt.write_text("{}")
            return GeometryCheck(pair, GeometryStatus.UNKNOWN, bind_file(receipt))

        session = SceneSession(invoke, request=req, registration=None, work=self.root / "job",
                               references=self.advice, backends={"tinycd": {"domain": "levir"}})
        with patch("agent_framework.scene_probe.inspect_inputs", inspect), patch(
                "agent_framework.scene_candidates.building_candidates",
                return_value={"candidates": {"tinycd": {}}}):
            reply = await session.act("inspect")
        self.assertEqual(reply["reason"], "inputs_inspected")
        self.assertFalse(reply["model_advice"]["registered"])
        self.assertEqual((await session.act("detect", backend="tinycd"))["reason"], "step_out_of_order")
        self.assertEqual((await session.act("geometry"))["reason"], "backend_unavailable")
        with patch("agent_framework.scene_measurement.measure_geometry", measure):
            decision = await session.act("geometry", backend="tinycd", selection_reason="test")
        self.assertEqual(decision["reason"], "geometry_unknown")
        self.assertFalse(decision["public_delivery"])
        for name in ("geometry", "detect", "review", "statistics"):
            self.assertEqual((await session.act(name))["reason"], "attempt_finished")

        async def verified(invoke, *, pair, work):
            receipt = work / "receipt.json"
            receipt.write_text("{}")
            return GeometryCheck(pair, GeometryStatus.VERIFIED, bind_file(receipt))

        both = {"tinycd": {"domain": "levir"}, "tinycd_whu": {"domain": "whu"}}
        session = SceneSession(invoke, request=req, registration=None, work=self.root / "strict",
                               references=self.advice, backends=both)
        with patch("agent_framework.scene_probe.inspect_inputs", inspect), patch(
                "agent_framework.scene_candidates.building_candidates",
                return_value={"candidates": both}), patch(
                "agent_framework.scene_measurement.measure_geometry", verified):
            await session.act("inspect")
            result = await session.act("geometry", backend="tinycd_whu")
            self.assertEqual(result["backends"], ["tinycd_whu"])
            self.assertEqual(result["delivery_kind"], "strict_full")
            self.assertEqual((await session.act("detect", backend="tinycd"))["reason"], "backend_unavailable")

        with Image.open(req["before"]) as image:
            image.save(req["after"], compress_level=1)
        req["after_sha256"] = sha256(Path(req["after"]).read_bytes()).hexdigest()
        self.assertNotEqual(req["before_sha256"], req["after_sha256"])
        session = SceneSession(invoke, request=req, registration=None, work=self.root / "duplicate",
                               references=self.advice, backends=both)
        with patch("agent_framework.scene_probe.inspect_inputs", inspect):
            self.assertEqual((await session.act("inspect"))["reason"], "not_temporal_pair")
