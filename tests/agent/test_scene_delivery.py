"""M7 request, report and scope binding regressions."""

from hashlib import sha256
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
import zlib

import numpy as np
from PIL import Image
import rasterio
from rasterio.transform import from_origin
from tifffile import TiffFile, imwrite

from agent_framework.scene_delivery import (prepare_building_statistics, read_bound_label_png,
                                            validate_label_image, verify_building_statistics)
from agent_framework.scene_geometry import bind_file
from agent_framework.scene_session import _png
from agent_framework.scene_status import DeliveryReceipt, MaskScope, evaluate_scene_status
from algorithms.change_statistics.report import analyze


class TestSceneDelivery(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.mask, self.digest = self.png("mask", [1, 1, 1, 1, 1, 1, 0, 0])

    def png(self, name, pixels, size=(4, 2)):
        path = self.root / f"{name}.png"
        Image.frombytes("L", size, bytes(pixels)).save(path)
        return path, sha256(path.read_bytes()).hexdigest()

    def prepare(self, name="first", **kwargs):
        selected = {"mask": self.mask, "mask_sha256": self.digest, "grid_size": (4, 2), "scheme": "tinycd"}
        return prepare_building_statistics(self.root / f"{name}.json", self.root / name,
                                           **(selected | kwargs))

    def call(self, prepared):
        run_id = "change_statistics_test"
        report = prepared.output_dir / run_id / "statistics.json"
        report.parent.mkdir()
        result = analyze(prepared.payload, report.parent)
        report.write_text(json.dumps(result), encoding="utf-8")
        summary = {key: value for key, value in result["building"].items() if key != "regions"}
        response = {"isError": False, "structuredContent": {"run_id": run_id,
                    "diagnostics": {"building": summary}, "artifacts": [
                        {"kind": "change_statistics", "path": str(report)}]}}
        return response

    def test_fully_valid_and_partial_counts(self):
        full = self.prepare(fully_valid=True)
        checked = verify_building_statistics(full, arguments=full.arguments, response=self.call(full))
        self.assertEqual((checked.changed_pixels, checked.valid_pixels, checked.region_count), (6, 8, 1))
        self.assertIsNone(checked.scope)
        valid, digest = self.png("coverage", [0, 0, 1, 1, 0, 0, 1, 1])
        partial = self.prepare("partial", valid_mask=valid, valid_mask_sha256=digest)
        checked = verify_building_statistics(partial, arguments=partial.arguments, response=self.call(partial))
        self.assertEqual((checked.changed_pixels, checked.valid_pixels, checked.region_count), (2, 4, 0))

    def test_bound_and_session_readers_reject_ambiguous_label_pngs(self):
        size = (4, 2)
        zero = Image.new("L", size)
        transparent = self.root / "transparent.png"
        zero.save(transparent, transparency=0)
        oriented = self.root / "oriented.png"
        exif = Image.Exif()
        exif[274] = 3
        zero.save(oriented, exif=exif)
        animated = self.root / "two-frames.png"
        zero.save(animated, save_all=True, append_images=[Image.new("L", size, 1)], duration=100, loop=0)

        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

        plain, _ = self.png("plain-zero", [0] * 8)
        original = plain.read_bytes()
        idat = original.index(b"IDAT") - 4
        animation = chunk(b"acTL", struct.pack(">II", 1, 0))
        frame = chunk(b"fcTL", struct.pack(">IIIIIHHBB", 0, *size, 0, 0, 1, 10, 0, 0))
        single_frame = self.root / "one-frame-apng.png"
        single_frame.write_bytes(original[:idat] + animation + frame + original[idat:])
        with Image.open(single_frame) as image:
            self.assertEqual(image.n_frames, 1)
            self.assertFalse(image.is_animated)
            self.assertEqual(image.get_format_mimetype(), "image/apng")

        for path in (transparent, oriented, animated, single_frame):
            with self.subTest(path=path.name):
                with Image.open(path) as image, self.assertRaisesRegex(ValueError, "single-frame"):
                    validate_label_image(image, size)
                with self.assertRaisesRegex(ValueError, "same-grid"):
                    read_bound_label_png(path, sha256(path.read_bytes()).hexdigest(), size)
                with self.assertRaisesRegex(ValueError, "^invalid_label_grid$"):
                    _png(bind_file(path), size, {0, 1})

    def test_default_exif_and_pixel_values_remain_caller_policy(self):
        size = (4, 2)
        path = self.root / "default-direction.png"
        exif = Image.Exif()
        exif[274] = 1
        Image.new("L", size, 255).save(path, exif=exif)
        binding = bind_file(path)
        self.assertEqual(read_bound_label_png(path, sha256(path.read_bytes()).hexdigest(), size).tobytes(),
                         bytes([255] * 8))
        self.assertEqual(_png(binding, size, {255}), bytes([255] * 8))
        with self.assertRaisesRegex(ValueError, "^invalid_label_values$"):
            _png(binding, size, {0, 1})

    def test_missing_wrong_or_empty_coverage(self):
        with self.assertRaisesRegex(ValueError, "one explicit support"):
            self.prepare()
        valid, digest = self.png("small", [1] * 4, size=(2, 2))
        with self.assertRaisesRegex(ValueError, "same-grid"):
            self.prepare(valid_mask=valid, valid_mask_sha256=digest)
        valid, digest = self.png("invalid", [0] * 8)
        with self.assertRaisesRegex(ValueError, "No valid pixels"):
            self.prepare(valid_mask=valid, valid_mask_sha256=digest)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.prepare(fully_valid=True, mask_sha256="wrong")

    def test_wrong_business_state_mask_and_valid_range(self):
        full = self.prepare(fully_valid=True)
        response = self.call(full)
        summary = response["structuredContent"]["diagnostics"]["building"]
        summary["status"] = "error"
        with self.assertRaisesRegex(ValueError, "did not succeed"):
            verify_building_statistics(full, arguments=full.arguments, response=response)
        summary["status"] = "ok"
        summary["mask"] = str(self.root / "different.png")
        with self.assertRaisesRegex(ValueError, "differ from"):
            verify_building_statistics(full, arguments=full.arguments, response=response)
        summary["mask"] = str(self.mask)
        summary["pixels"]["valid"] = 7
        with self.assertRaisesRegex(ValueError, "differ from"):
            verify_building_statistics(full, arguments=full.arguments, response=response)

    def test_previous_report_or_modified_manifest_are_rejected(self):
        first = self.prepare(fully_valid=True)
        previous = self.call(first)
        with self.assertRaises(FileExistsError):
            self.prepare(fully_valid=True)
        second = self.prepare("second", fully_valid=True)
        with self.assertRaisesRegex(ValueError, "current run"):
            verify_building_statistics(second, arguments=second.arguments, response=previous)
        response = self.call(second)
        second.manifest.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "bound request"):
            verify_building_statistics(second, arguments=second.arguments, response=response)

    def test_restored_tiff_preserves_grid_physical_nodata_and_valid_denominator(self):
        path = self.root / "mask_label.tif"
        transform = from_origin(100, 200, 3, 4)
        data = np.array([[255, 1, 1, 1], [1, 1, 1, 0]], dtype=np.uint8)
        with rasterio.open(path, "w", driver="GTiff", height=2, width=4, count=1, dtype="uint8",
                           nodata=255, transform=transform, crs="EPSG:3857") as image:
            image.write(data, 1)
        digest = sha256(path.read_bytes()).hexdigest()
        selected = {"mask": path, "mask_sha256": digest, "tiff_crs": "EPSG:3857"}
        with self.assertRaisesRegex(ValueError, "bound.*grid"):
            self.prepare(tiff_transform=tuple(from_origin(99, 200, 3, 4))[:6], **selected)
        scope = MaskScope("a", "1", "pair-grid", digest, f"tiff-nodata:{digest}")
        prepared = self.prepare(tiff_transform=tuple(transform)[:6], scope=scope, **selected)
        self.assertEqual(prepared.payload["inputs"]["building"], {"scheme": "tinycd", "mask": str(path.resolve())})
        measured = verify_building_statistics(prepared, arguments=prepared.arguments, response=self.call(prepared))
        self.assertEqual((measured.changed_pixels, measured.valid_pixels, measured.region_count), (6, 7, 1))
        self.assertEqual(measured.scope, scope)

        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(path, "r+") as image:
            image.write_mask(np.full(data.shape, 255, dtype=np.uint8))
        digest = sha256(path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "valid bits disagree"):
            self.prepare("bad-bits", tiff_transform=tuple(transform)[:6],
                         **(selected | {"mask_sha256": digest}))

    def test_restored_tiff_rejects_a_second_logical_image(self):
        path = self.root / "multipage.tif"
        transform = from_origin(100, 200, 3, 4)
        data = np.array([[255, 1, 1, 1], [1, 1, 1, 0]], dtype=np.uint8)
        with rasterio.open(path, "w", driver="GTiff", height=2, width=4, count=1, dtype="uint8",
                           nodata=255, transform=transform, crs="EPSG:3857") as image:
            image.write(data, 1)
        imwrite(path, np.zeros_like(data), append=True, photometric="minisblack", metadata=None)
        with TiffFile(path) as image:
            self.assertEqual(len(image.pages), 2)
            self.assertFalse(image.pages[1].is_mask)
        with self.assertRaisesRegex(ValueError, "independent image pages"):
            self.prepare(mask=path, mask_sha256=sha256(path.read_bytes()).hexdigest(),
                         tiff_transform=tuple(transform)[:6], tiff_crs="EPSG:3857")

    def test_restored_tiff_rejects_nondefault_orientation(self):
        path = self.root / "orientation-6.tif"
        data = np.array([[255, 1, 1, 1], [1, 1, 1, 0]], dtype=np.uint8)
        imwrite(path, data, photometric="minisblack", metadata=None,
                extratags=[(274, "H", 1, 6, False), (42113, "s", 0, "255", False)])
        with TiffFile(path) as image:
            self.assertEqual(image.pages[0].tags["Orientation"].value, 6)
        with self.assertRaisesRegex(ValueError, "default orientation"):
            self.prepare(mask=path, mask_sha256=sha256(path.read_bytes()).hexdigest(),
                         tiff_transform=tuple(rasterio.Affine.identity())[:6])

    def test_restored_tiff_rejects_miniswhite_samples_that_pillow_inverts(self):
        path = self.root / "miniswhite.tif"
        data = np.array([[255, 1, 0]], dtype=np.uint8)
        imwrite(path, data, photometric="miniswhite", metadata=None,
                extratags=[(42113, "s", 0, "255", False)])
        with Image.open(path) as image:
            self.assertEqual(image.mode, "L")
            self.assertEqual(list(image.tobytes()), [0, 254, 255])
        with rasterio.open(path) as image:
            np.testing.assert_array_equal(image.read(1), data)
        with self.assertRaisesRegex(ValueError, "unindexed single-sample MINISBLACK"):
            self.prepare(mask=path, mask_sha256=sha256(path.read_bytes()).hexdigest(), grid_size=(3, 1),
                         tiff_transform=tuple(rasterio.Affine.identity())[:6])

    def test_restored_tiff_rejects_single_band_palette_indices(self):
        path = self.root / "indexed.tif"
        data = np.array([[255, 1, 0]], dtype=np.uint8)
        palette = np.zeros((3, 256), dtype=np.uint16)
        palette[0, 0] = palette[1, 1] = palette[2, 255] = 65535
        imwrite(path, data, photometric="palette", colormap=palette, metadata=None,
                extratags=[(42113, "s", 0, "255", False)])
        with TiffFile(path) as image:
            self.assertEqual(image.pages[0].samplesperpixel, 1)
            self.assertEqual(image.pages[0].photometric.name, "PALETTE")
        with self.assertRaisesRegex(ValueError, "unindexed single-sample MINISBLACK"):
            self.prepare(mask=path, mask_sha256=sha256(path.read_bytes()).hexdigest(), grid_size=(3, 1),
                         tiff_transform=tuple(rasterio.Affine.identity())[:6])

    def test_restored_tiff_accepts_an_embedded_nodata_consistent_mask(self):
        path = self.root / "embedded-mask.tif"
        transform = from_origin(100, 200, 3, 4)
        data = np.array([[255, 1, 1, 1], [1, 1, 1, 0]], dtype=np.uint8)
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(
            path, "w", driver="GTiff", height=2, width=4, count=1, dtype="uint8",
            nodata=255, transform=transform, crs="EPSG:3857",
        ) as image:
            image.write(data, 1)
            image.write_mask(np.where(data == 255, 0, 255).astype(np.uint8))
        with TiffFile(path) as image:
            self.assertEqual(len(image.pages), 2)
            self.assertTrue(image.pages[1].is_mask)
        self.assertFalse(path.with_name(path.name + ".msk").exists())
        prepared = self.prepare(mask=path, mask_sha256=sha256(path.read_bytes()).hexdigest(),
                                tiff_transform=tuple(transform)[:6], tiff_crs="EPSG:3857")
        measured = verify_building_statistics(prepared, arguments=prepared.arguments, response=self.call(prepared))
        self.assertEqual((measured.changed_pixels, measured.valid_pixels, measured.region_count), (6, 7, 1))

    def test_same_empty_mask_across_requests_or_valid_regions_cannot_publish(self):
        empty, digest = self.png("empty", [0] * 8)
        valid_a, digest_a = self.png("left", [1, 1, 0, 0, 1, 1, 0, 0])
        valid_b, digest_b = self.png("right", [0, 0, 1, 1, 0, 0, 1, 1])
        scope_a = MaskScope("a", "1", "pair-grid", digest, digest_a)
        with self.assertRaisesRegex(ValueError, "selected scope"):
            self.prepare(mask=empty, mask_sha256=digest, valid_mask=valid_a,
                         valid_mask_sha256=digest_a, scope=MaskScope("a", "1", "pair-grid", digest, digest_b))
        scope_b = MaskScope("b", "2", "pair-grid", digest, digest_b)
        prepared = self.prepare(mask=empty, mask_sha256=digest, valid_mask=valid_b,
                                valid_mask_sha256=digest_b, scope=scope_b)
        statistics = verify_building_statistics(prepared, arguments=prepared.arguments, response=self.call(prepared))
        self.assertEqual((statistics.changed_pixels, statistics.valid_pixels, statistics.region_count), (0, 4, 0))
        publication = DeliveryReceipt(scope_a, "strict_partial")
        final = evaluate_scene_status("a", "1", candidate=scope_a, review=scope_a, statistics=statistics.scope,
                                      eligibility=publication, publication=publication)
        self.assertEqual(final.business, "reviewed")
        self.assertFalse(final.statistics_verified)


if __name__ == "__main__":
    unittest.main()
