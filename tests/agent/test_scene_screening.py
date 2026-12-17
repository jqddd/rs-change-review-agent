from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from agent_framework.scene_geometry import GeometryCheck, GeometryStatus, bind_file, bind_pair
from agent_framework.scene_screening import compare_native_layout, informative
from agent_framework.scene_session import SceneSession


class ScreeningTests(IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.before, self.after = self.root / "a.png", self.root / "b.png"
        self.rng = np.random.default_rng(1905)
        self.a = self.rng.integers(0, 220, (32, 32), dtype=np.uint8)
        self.save(self.a, self.before)
        self.save(self.a + 10, self.after)

    def save(self, array, path):
        Image.fromarray(array).resize((256, 256), Image.Resampling.NEAREST).convert("RGB").save(path)

    def test_layout_spread_and_constant(self):
        def check():
            return compare_native_layout(bind_pair(self.before, self.after, target=(0, 0, 256, 256)))["passed"]
        self.assertTrue(check())
        sparse = np.zeros_like(self.a)
        sparse[:8, :8] = self.a[:8, :8]
        sparse[:8, 24:] = self.a[:8, 24:]
        self.save(sparse, self.after)
        result = compare_native_layout(bind_pair(self.before, self.after, target=(0, 0, 256, 256)))
        self.assertEqual(result["matched_blocks"], 2)
        self.assertTrue(result["passed"])
        other = self.rng.integers(0, 220, self.a.shape, dtype=np.uint8)
        other[:16, :16] = self.a[:16, :16]
        self.save(other, self.after)
        self.assertFalse(check())
        self.save(np.zeros_like(self.a), self.after)
        self.assertFalse(informative(self.after))
        self.assertFalse(check())

    async def run_case(self, mode, status, warning=True, registered=False):
        request = dict(before=str(self.before), after=str(self.after), target=[0, 0, 256, 256],
                       id="test", intent="estimate_allowed", declared_source=None, manifest_sha256="c"*64,
                       before_sha256=bind_file(self.before).sha256, after_sha256=bind_file(self.after).sha256)
        reg = {**request, "source": "levir", "same_parent": True, "temporal_pair": True,
               "published_grid_comparable": True, "source_conflict": False} if registered else None
        async def invoke(*args):
            return {"isError": False}

        async def inspect(call, *, before, after, target, work):
            await call("scene_review", "rs_inspect_pair_grid", {})
            support = work / "support.png"
            Image.new("L", (256, 256), 1).save(support)
            return dict(before=before, after=after, support=support, valid_pixels=65536, pixel_grid_checked=True,
                        quality="risk" if warning else "normal", quality_usable=not warning, flags=[],
                        reason="suspected_sharpness_loss" if warning else None)

        async def measure(call, *, pair, work):
            f = work / "geometry.json"
            f.write_text('{"reason":"insufficient_independent_target_evidence"}')
            return GeometryCheck(pair, status, bind_file(f))

        session = SceneSession(invoke, request=request, registration=reg,
                               work=self.root / f"{mode}-{status}-{warning}-{registered}", web_mode=mode,
                               references=Mock(**{"describe.return_value": {}}), backends={"tinycd": {"domain": "levir"}})
        with patch("agent_framework.scene_probe.inspect_inputs", inspect), patch(
                "agent_framework.scene_candidates.building_candidates", return_value={"candidates": {"tinycd": {}}}), patch(
                "agent_framework.scene_measurement.measure_geometry", measure):
            reply = await session.act("inspect")
            if reply["outcome"] == "diagnosis":
                return reply
            return await session.act("geometry", **({} if registered else {"backend": "tinycd"}))

    async def test_quick_estimates_but_cannot_override_conflict(self):
        for status in (GeometryStatus.UNKNOWN, GeometryStatus.VERIFIED):
            self.assertEqual((await self.run_case("quick", status))["delivery_kind"], "estimate")
        for status in (GeometryStatus.MISALIGNED, GeometryStatus.CONFLICT, GeometryStatus.MISMATCH):
            self.assertEqual((await self.run_case("quick", status))["outcome"], "diagnosis")

    async def test_strict_rejects_warning_and_unknown_even_if_registered(self):
        for registered in (True, False):
            for warning in (True, False):
                result = await self.run_case("strict", GeometryStatus.UNKNOWN, warning, registered)
                self.assertEqual(result["reason"], "suspected_sharpness_loss" if warning else "geometry_unknown")
