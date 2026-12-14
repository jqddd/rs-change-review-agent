import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
import warnings
import zlib

import numpy as np
from PIL import Image, PngImagePlugin
import rasterio
from rasterio.errors import NotGeoreferencedWarning

from agent_framework.scene_probe import inspect_inputs


def png_chunk(kind, payload):
    chunk = kind + payload
    return struct.pack(">I", len(payload)) + chunk + struct.pack(">I", zlib.crc32(chunk))


class SceneProbeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.before = self.root / "a.png"
        self.after = self.root / "b.png"
        self.write_images(256, 256)
        self.calls = []
        self.flags = []
        self.error = None
        self.enterContext(warnings.catch_warnings())
        warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

    def write_images(self, width, height):
        yy, xx = np.indices((height, width), dtype=np.uint16)
        source = np.stack((xx % 256, yy % 256, (xx // 256 + yy // 256) % 256), axis=-1).astype(np.uint8)
        Image.fromarray(source).save(self.before)
        Image.fromarray(255 - source).save(self.after)
        return source

    async def invoke(self, service, tool, arguments):
        self.assertEqual(service, "scene_review")
        self.calls.append((tool, arguments))
        out = Path(arguments["output_dir"]) / "test_run"
        out.mkdir()
        record = out / "result.json"
        artifacts = [{"kind": "run_record", "path": str(record)}]
        if tool == "rs_inspect_pair_grid":
            grids = []
            for key in ("image_before", "image_after"):
                with rasterio.open(arguments[key]) as image:
                    grids.append(dict(width=image.width, height=image.height, bands=image.count,
                                      dtype=list(image.dtypes), nodata=[str(v) if v is not None else None
                                                                        for v in image.nodatavals],
                                      crs=image.crs.to_wkt() if image.crs else None,
                                      transform=list(image.transform)[:6]))
            same_grid = all(grids[0][key] == grids[1][key] for key in ("width", "height", "crs", "transform"))
            diagnostics = dict(before=grids[0], after=grids[1], same_grid_metadata=same_grid)
            if self.error == "grid":
                diagnostics["same_grid_metadata"] = "true"
        else:
            self.assertEqual(tool, "rs_check_image_quality")
            if self.error == "tool":
                return {"isError": True, "content": []}
            if self.error == "changed_input":
                Image.new("RGB", (256, 256), (2, 2, 2)).save(arguments["image_after"])
            metrics = out / "quality_metrics.json"
            diagnostics = dict(assessment="review" if self.flags else "metrics_only",
                               threshold_profile="uncalibrated_v1", heuristic_flags=self.flags, pair={})
            metrics.write_text(json.dumps(diagnostics), encoding="utf-8")
            if self.error == "metrics":
                metrics.write_text("{}", encoding="utf-8")
            artifacts.append({"kind": "quality_measurements", "path": str(metrics)})
        payload = dict(schema_version="0.1", run_id=out.name, diagnostics=diagnostics, artifacts=artifacts)
        record.write_text(json.dumps(payload), encoding="utf-8")
        return {"isError": False, "structuredContent": payload,
                "content": [{"type": "text", "text": json.dumps(payload)}]}

    async def inspect(self, target=(0, 0, 256, 256)):
        work = self.root / f"visit_{len(list(self.root.glob('visit_*')))}"
        work.mkdir()
        return await inspect_inputs(self.invoke, before=self.before, after=self.after, target=target, work=work)

    async def test_native_opens_quality_on_unchanged_originals(self):
        result = await self.inspect()
        self.assertEqual((result["before"], result["after"]), (self.before, self.after))
        self.assertEqual((result["quality"], result["quality_usable"], result["reason"]), ("normal", True, None))
        self.assertEqual(result["valid_pixels"], 65536)
        with Image.open(result["support"]) as image:
            self.assertEqual((image.mode, image.getextrema()), ("L", (1, 1)))

    async def test_parent_pair_sends_exact_crop_without_resizing(self):
        source = self.write_images(512, 512)
        result = await self.inspect((113, 241, 256, 256))
        self.assertTrue(result["quality_usable"])
        self.assertEqual(Path(self.calls[0][1]["image_before"]), self.before)
        self.assertEqual(Path(self.calls[1][1]["image_before"]), result["before"])
        with Image.open(result["before"]) as image:
            np.testing.assert_array_equal(np.asarray(image), source[241:497, 113:369])
        with Image.open(result["after"]) as image:
            np.testing.assert_array_equal(np.asarray(image), 255 - source[241:497, 113:369])

    async def test_alpha_invalid_and_translucent_pixels_cannot_enter_quality(self):
        for alpha_value in (0, 127):
            with self.subTest(alpha=alpha_value):
                with Image.open(self.after) as image:
                    rgba = image.convert("RGBA")
                rgba.putpixel((23, 31), (0, 10, 30, alpha_value))
                rgba.save(self.after)
                result = await self.inspect()
                self.assertEqual((result["quality_usable"], result["reason"], result["valid_pixels"]),
                                 (False, "partial_joint_support", 65535))
                self.assertEqual(self.calls[-1][0], "rs_inspect_pair_grid")
                with Image.open(result["support"]) as image:
                    self.assertEqual(image.getpixel((23, 31)), 0)
                with Image.open(result["after"]) as image:
                    self.assertEqual(image.info["fully_valid"], "false")
                    self.assertEqual(image.info["NoData_mask"], str(result["support"]))

    async def test_zero_support_is_distinguished_from_unverified_explicit_mask(self):
        Image.new("RGBA", (256, 256), (1, 2, 3, 0)).save(self.after)
        empty = await self.inspect()
        self.assertEqual((empty["quality"], empty["reason"], empty["valid_pixels"]),
                         ("unusable", "no_joint_support", 0))
        info = PngImagePlugin.PngInfo()
        info.add_text("NoData_mask", "unbound_external.png")
        Image.new("RGB", (256, 256)).save(self.after, pnginfo=info)
        unknown = await self.inspect()
        self.assertEqual((unknown["quality"], unknown["reason"], unknown["valid_pixels"]),
                         ("risk", "explicit_support_unverified", None))
        self.assertIsNone(unknown["support"])

    async def test_rgb_transparency_cannot_be_silently_removed(self):
        image = Image.new("RGB", (256, 256), (12, 34, 56))
        image.putpixel((14, 29), (0, 0, 0))
        image.save(self.after, transparency=(0, 0, 0))
        result = await self.inspect()
        self.assertFalse(result["quality_usable"])
        self.assertEqual(result["valid_pixels"], 65535)
        with Image.open(result["support"]) as support:
            self.assertEqual(support.getpixel((14, 29)), 0)

    async def test_animated_png_with_one_or_two_frames_is_refused_before_m1(self):
        frame = Image.new("RGB", (256, 256), (3, 4, 5))
        other = Image.new("RGB", (256, 256), (6, 7, 8))
        frame.save(self.after)
        plain = self.after.read_bytes()
        controls = (png_chunk(b"acTL", struct.pack(">II", 1, 0))
                    + png_chunk(b"fcTL", struct.pack(">IIIIIHHBB", 0, 256, 256, 0, 0, 1, 10, 0, 0)))
        one = plain[:33] + controls + plain[33:]
        frame.save(self.after, save_all=True, append_images=[other], duration=100)
        two = self.after.read_bytes()
        for count, apng in ((1, one), (2, two)):
            with self.subTest(frames=count):
                self.after.write_bytes(apng)
                self.assertIn(b"acTL", self.after.read_bytes())
                with Image.open(self.after) as image:
                    self.assertEqual(image.n_frames, count)
                result = await self.inspect()
                self.assertEqual(result["reason"], "ambiguous_source_frames")
                self.assertIsNone(result["support"])
                self.assertEqual(self.calls, [])

    async def test_multiframe_tiff_is_refused_before_m1(self):
        self.after = self.root / "b.tiff"
        frame = Image.new("RGB", (256, 256), (3, 4, 5))
        frame.save(self.after, save_all=True, append_images=[Image.new("RGB", frame.size)])
        result = await self.inspect()
        self.assertEqual(result["reason"], "ambiguous_source_frames")
        self.assertEqual(self.calls, [])

    async def test_nondefault_orientation_is_refused_in_jpeg_png_and_tiff(self):
        orientation = Image.Exif()
        orientation[274] = 6
        for suffix in ("jpg", "png", "tiff"):
            with self.subTest(suffix=suffix):
                self.after = (self.root / "b").with_suffix(f".{suffix}")
                Image.new("RGB", (256, 256)).save(self.after, exif=orientation)
                result = await self.inspect()
                self.assertEqual(result["reason"], "ambiguous_source_orientation")
                self.assertEqual(self.calls, [])

    async def test_png_exif_after_idat_is_also_checked(self):
        orientation = Image.Exif()
        orientation[274] = 6
        payload = orientation.tobytes()[6:]
        png = self.after.read_bytes()
        self.after.write_bytes(png[:-12] + png_chunk(b"eXIf", payload) + png[-12:])
        result = await self.inspect()
        self.assertEqual(result["reason"], "ambiguous_source_orientation")
        self.assertEqual(self.calls, [])

    async def test_single_frame_explicit_default_orientation_remains_valid(self):
        orientation = Image.Exif()
        orientation[274] = 1
        for suffix in ("jpg", "png", "tiff"):
            with self.subTest(suffix=suffix):
                self.after = (self.root / "b").with_suffix(f".{suffix}")
                Image.new("RGB", (256, 256), (12, 34, 56)).save(self.after, exif=orientation)
                result = await self.inspect()
                self.assertTrue(result["quality_usable"])
                self.assertEqual(result["valid_pixels"], 65536)

    async def test_out_of_bounds_and_mismatched_grid_never_reach_quality(self):
        result = await self.inspect((1, 0, 256, 256))
        self.assertEqual(result["reason"], "target_out_of_bounds")
        Image.new("RGB", (512, 256)).save(self.after)
        result = await self.inspect()
        self.assertEqual(result["reason"], "grid_metadata_disagree")
        self.assertEqual([name for name, _ in self.calls], ["rs_inspect_pair_grid"] * 2)

    async def test_legacy_advisory_and_sharpness_stop_remain_distinct(self):
        self.flags = ["pair.after_has_lower_gradient_metrics"]
        review = await self.inspect()
        self.assertEqual((review["quality"], review["quality_usable"], review["reason"]),
                         ("risk", True, "quality_advisory"))
        self.flags.append("after.low_laplacian_variance_screening")
        stop = await self.inspect()
        self.assertEqual((stop["quality"], stop["quality_usable"], stop["reason"]),
                         ("risk", False, "suspected_sharpness_loss"))
        self.flags = ["before.low_texture_or_constant"]
        stop = await self.inspect()
        self.assertEqual((stop["quality_usable"], stop["reason"]), (False, "insufficient_texture"))

    async def test_tool_failure_metadata_disagreement_metric_swap_and_input_mutation_raise(self):
        for problem in ("tool", "grid", "metrics", "changed_input"):
            with self.subTest(problem=problem):
                self.error = problem
                with self.assertRaises((RuntimeError, ValueError)):
                    await self.inspect()
