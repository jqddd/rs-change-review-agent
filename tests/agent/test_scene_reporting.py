"""Contract tests for M6 review and M7 statistics MCP adapters."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock

from PIL import Image

from agent_framework.scene_reporting import measure_mask, review_mask
from agent_framework.scene_status import MaskScope
from algorithms.change_statistics.report import analyze


QUESTIONS = {"building": ["pixels", "regions"]}
M6 = "rs_review_change_mask"
M7 = "rs_summarize_change_statistics"


class SceneReportingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.mask = self.root / "changes.png"
        self.support = self.root / "support.png"
        self.review_work = self.root / "review"
        self.measure_work = self.root / "measure"
        self.review_work.mkdir()
        self.measure_work.mkdir()
        # A 4x5 region is in scope. A separate 2x2 positive region is outside support.
        self.write_png(self.mask, lambda x, y: (x < 4 and y < 5) or (x >= 8 and y >= 6))
        self.write_png(self.support, lambda x, y: x < 8)
        self.regions = [{"id": 1, "area": 20, "below_size": False, "bbox": [0, 0, 4, 5], "point_xy": [1, 1]}]
        self.valid_pixels = 64
        self.invoke = AsyncMock(side_effect=self.reply)

    def write_png(self, path, active, shape=(10, 8)):
        pixels = bytes(active(x, y) for y in range(shape[1]) for x in range(shape[0]))
        Image.frombytes("L", shape, pixels).save(path)

    def scope(self):
        return MaskScope(
            "request-1", "attempt-1", "pair-and-grid",
            sha256(self.mask.read_bytes()).hexdigest(),
            sha256(self.support.read_bytes()).hexdigest(),
        )

    async def reply(self, service, tool, args):
        self.assertEqual(service, "scene_review")
        work = self.review_work if tool == M6 else self.measure_work
        output = Path(args["output_dir"])
        self.assertTrue(output.is_relative_to(work) and output.is_dir())
        if tool == M6:
            self.assertEqual(set(args), {"mask_path", "valid_mask", "output_dir"})
            self.assertEqual((args["mask_path"], args["valid_mask"]), (str(self.mask), str(self.support)))
            request = {
                "mask": {"path": args["mask_path"], "foreground": 1},
                "valid": {"path": args["valid_mask"], "foreground": 1},
                "fully_valid": False, "methods": [], "size": 16, "connectivity": 8,
            }
            folder = output / "mask_review_test"
            folder.mkdir()
            report = folder / "report.json"
            result = {"request": request, "regions": self.regions, "valid_pixels": self.valid_pixels,
                      "size": 16, "connectivity": 8, "applied": False, "candidates": {}}
            report.write_text(json.dumps(result), encoding="utf-8")
            diagnostics = {
                "valid_pixels": self.valid_pixels, "region_count": len(self.regions),
                "suspect_regions": [region for region in self.regions if region["below_size"]][:20],
                "applied": False, "candidates": {},
            }
            kind = "mask_review_report"
        else:
            self.assertEqual(tool, M7)
            self.assertEqual(set(args), {"analysis_manifest", "output_dir"})
            manifest = Path(args["analysis_manifest"])
            self.assertTrue(manifest.is_relative_to(work))
            request = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(request["questions"], QUESTIONS)
            self.assertEqual(request["inputs"]["building"]["mask"], str(self.mask))
            self.assertEqual(request["inputs"]["building"]["valid_mask"], str(self.support))
            folder = output / "change_statistics_test"
            folder.mkdir()
            report = folder / "statistics.json"
            result = analyze(request, folder)
            report.write_text(json.dumps(result), encoding="utf-8")
            diagnostics = {
                "building": {key: value for key, value in result["building"].items() if key != "regions"}
            }
            kind = "change_statistics"
        return {
            "isError": False,
            "content": [],
            "structuredContent": {
                "run_id": folder.name, "diagnostics": diagnostics,
                "artifacts": [{"kind": kind, "path": str(report)}],
            },
        }

    async def review(self, **kwargs):
        return await review_mask(
            self.invoke, mask=self.mask, support=self.support,
            **({"scope": self.scope(), "work": self.review_work} | kwargs),
        )

    async def measure(self, **kwargs):
        return await measure_mask(
            self.invoke, mask=self.mask, support=self.support,
            **({"scope": self.scope(), "work": self.measure_work} | kwargs),
        )

    async def test_native_m6_and_default_m7_preserve_scope_and_exclude_outside_support(self):
        review = await self.review()
        measure = await self.measure()
        self.assertEqual(review, {"accepted": True, "scope": self.scope(), "reason": None,
                                  "small_region_count": 0, "small_region_pixels": 0})
        self.assertEqual(measure["scope"], self.scope())
        self.assertEqual(
            (measure["changed_pixels"], measure["valid_pixels"], measure["region_count"]),
            (20, 64, 1),
        )
        self.assertEqual(measure["report"].name, "statistics.json")
        self.assertTrue(measure["report"].is_file())
        calls = self.invoke.await_args_list
        self.assertEqual([call.args[:2] for call in calls], [("scene_review", M6), ("scene_review", M7)])
        for work, call in zip((self.review_work, self.measure_work), calls):
            receipt = json.loads((work / "receipt.json").read_text(encoding="utf-8"))
            self.assertEqual((receipt["service"], receipt["tool"], receipt["arguments"]), call.args)
            self.assertIn("structuredContent", receipt["response"])

    async def test_m6_small_region_warns_and_preserves_mask_for_m7(self):
        self.write_png(self.mask, lambda x, y: x == 0 and y == 0)
        self.regions = [{"id": 1, "area": 1, "below_size": True, "bbox": [0, 0, 1, 1], "point_xy": [0, 0]}]
        before = (self.mask.read_bytes(), self.support.read_bytes())
        review = await self.review()
        self.assertEqual(review, {"accepted": True, "scope": self.scope(), "reason": "small_regions_present",
                                  "small_region_count": 1, "small_region_pixels": 1})
        measure = await self.measure()
        self.assertEqual((measure["scope"], measure["changed_pixels"], measure["valid_pixels"]),
                         (review["scope"], 1, 64))
        self.assertEqual((self.mask.read_bytes(), self.support.read_bytes()), before)

    async def test_m6_empty_support_is_rejected_before_dispatch(self):
        self.write_png(self.support, lambda _x, _y: False)
        review = await self.review()
        self.assertIs(review["accepted"], False)
        self.assertEqual(review["reason"], "no_valid_pixels")
        self.invoke.assert_not_awaited()

    async def test_m6_counts_all_small_regions_beyond_the_summary_and_checks_the_tail(self):
        positions = [(x, y) for y in range(0, 12, 3) for x in range(0, 19, 3)][:22]
        extra = (1, 9)
        active = set(positions) | {extra, (19, 11)}
        self.write_png(self.mask, lambda x, y: (x, y) in active, (20, 12))
        self.write_png(self.support, lambda x, _y: x < 19, (20, 12))
        self.valid_pixels = 228
        self.regions = [{"id": i, "area": 1, "below_size": True, "bbox": [x, y, x + 1, y + 1],
                         "point_xy": [x, y]} for i, (x, y) in enumerate(positions, 1)]
        self.regions[-1].update(area=2, bbox=[0, 9, 2, 10])
        review = await self.review()
        self.assertEqual(review, {"accepted": True, "scope": self.scope(), "reason": "small_regions_present",
                                  "small_region_count": 22, "small_region_pixels": 23})
        receipt = json.loads((self.review_work / "receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(len(receipt["response"]["structuredContent"]["diagnostics"]["suspect_regions"]), 20)

        # A tampered record beyond the SDK summary must still fail verification.
        self.review_work = self.root / "tampered-tail"
        self.review_work.mkdir()
        self.regions[-1]["area"] = 1
        with self.assertRaisesRegex(ValueError, "region records differ"):
            await self.review()

    async def test_m6_rejects_malformed_or_plausibly_changed_region_fields(self):
        original = self.regions[0].copy()
        for index, (field, value) in enumerate((("area", 20.0), ("area", -1), ("area", 21),
                                                ("bbox", [0, 0, 11, 8]), ("point_xy", [2, 2]),
                                                ("id", True), ("below_size", True))):
            with self.subTest(field=field, value=value):
                self.review_work = self.root / f"bad-region-{index}"
                self.review_work.mkdir()
                self.regions = [original | {field: value}]
                with self.assertRaisesRegex(ValueError, "region records differ"):
                    await self.review()

    async def test_bad_questions_and_wrong_mask_or_support_hash_never_dispatch(self):
        for questions in ({}, {"building": ["pixels"]}, {"building": ["regions", "pixels"]}):
            with self.subTest(questions=questions), self.assertRaises(ValueError):
                await self.measure(questions=questions)
        for field in ("mask_id", "valid_support_id"):
            wrong_scope = replace(self.scope(), **{field: "f" * 64})
            with self.subTest(field=field), self.assertRaises(ValueError):
                await self.review(scope=wrong_scope)
            with self.subTest(field=field), self.assertRaises(ValueError):
                await self.measure(scope=wrong_scope, questions=QUESTIONS)
        self.invoke.assert_not_awaited()

    async def test_m6_refuses_modified_or_mismatched_review_evidence(self):
        for field, value in (("applied", True), ("valid_pixels", 63)):
            async def wrong(*args):
                raw = await self.reply(*args)
                raw["structuredContent"]["diagnostics"][field] = value
                return raw

            self.review_work = self.root / field
            self.review_work.mkdir()
            self.invoke.side_effect = wrong
            with self.subTest(field=field), self.assertRaises(ValueError):
                await self.review()

    async def test_m7_propagates_sdk_transport_and_rejects_error_business_status(self):
        self.invoke.side_effect = OSError("service disconnected")
        with self.assertRaisesRegex(OSError, "service disconnected"):
            await self.measure()

        self.measure_work = self.root / "error-status"
        self.measure_work.mkdir()

        async def unsuccessful(*args):
            raw = await self.reply(*args)
            raw["structuredContent"]["diagnostics"]["building"]["status"] = "error"
            return raw

        self.invoke.side_effect = unsuccessful
        with self.assertRaises(ValueError):
            await self.measure(questions=QUESTIONS)


if __name__ == "__main__":
    unittest.main()
