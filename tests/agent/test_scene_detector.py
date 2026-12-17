"""Verify the Scene C detector adapter with local images and historical MCP shapes."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from agent_framework.scene_detector import detect_buildings


TECHNICAL_ERROR = (ValueError, RuntimeError, OSError)
GRID = (256, 256)
TOOLS = {
    "tinycd": "rs_tinycd_detect_buildings",
    "tinycd_whu": "rs_tinycd_whu_detect_buildings",
    "schanger": "schanger_detect_building_change",
    "fotbcd_hybridsiam": "fotbcd_detect_building_change",
}


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def response(payload, *, structured=True, error=False):
    wire = {"isError": error, "content": [{"type": "text", "text": json.dumps(payload)}]}
    if structured:
        wire["structuredContent"] = payload
    return wire


class SceneDetectorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.before = self.root / "before.png"
        self.after = self.root / "after.png"
        self.checkpoint = self.root / "test-checkpoint.bin"
        self.checkpoint.write_bytes(b"dummy checkpoint metadata for the adapter test")
        self.checkpoint_hash = file_hash(self.checkpoint)
        Image.new("RGB", GRID, "red").save(self.before)
        Image.new("RGB", GRID, "blue").save(self.after)

    def new_work(self):
        work = self.root / f"attempt-{len(list(self.root.glob('attempt-*')))}"
        work.mkdir()
        return work

    async def detect(self, invoke, *, work, backend="tinycd", checkpoint_hash=None, **options):
        return await detect_buildings(
            invoke,
            backend=backend,
            before=self.before,
            after=self.after,
            work=work,
            checkpoint=self.checkpoint,
            checkpoint_sha256=checkpoint_hash or self.checkpoint_hash,
            **options,
        )

    async def test_expert_receipts_require_deployed_weight(self):
        for name in ("schanger_plus", "gz_dminet", "bandon_tinycd", "mci"):
            for valid in (True, False):
                work = self.new_work()
                async def invoke(service, tool, arguments):
                    self.assertEqual((service, tool), (name, name + "_detect_building_change"))
                    mask = work / "raw" / "label.png"
                    Image.new("L", GRID, 0).save(mask)
                    return response({"mask_path": str(mask), "changed_pixels": 0,
                                     "weight_sha256": self.checkpoint_hash if valid else "0" * 64},
                                    structured=False)
                if valid:
                    self.assertEqual((await self.detect(invoke, work=work, backend=name))["backend"], name)
                else:
                    with self.assertRaisesRegex(ValueError, "Expert receipt"):
                        await self.detect(invoke, work=work, backend=name)

    def make_payload(self, artifact, backend, size):
        if backend in {"schanger", "fotbcd_hybridsiam"}:
            return {"mask_path": str(artifact), "changed_pixels": 1}
        width, height = size
        return {
            "schema_version": "0.1",
            "run_id": "fixture",
            "artifacts": [{
                "kind": "mask_label",
                "path": str(artifact),
                "encoding": "uint8",
                "labels": {"0": "unchanged_or_other", "1": "building_change"},
                "shape": [height, width],
                "reference": str(self.before),
                "coordinate_system": "pixel",
                "origin": "top_left",
                "x_direction": "right",
                "y_direction": "down",
                "valid_region": [0, 0, width, height],
                "alignment_verified": False,
                "georeferencing": None,
            }],
            "diagnostics": {"changed_pixels": 1, "total_pixels": width * height},
            "provenance": {
                "weight_path": str(self.checkpoint),
                "weight_sha256": self.checkpoint_hash,
                "inputs": {"image_before": str(self.before), "image_after": str(self.after)},
            },
        }

    def fake_detector(self, work, backend="tinycd", *, artifact=None, foreground=1, size=GRID):
        async def invoke(service, tool, arguments):
            self.assertEqual((service, tool), (backend, TOOLS[backend]))
            pair = {"image_before": str(self.before), "image_after": str(self.after)}
            output_root = work / "raw"
            if backend in {"tinycd", "tinycd_whu"}:
                self.assertEqual(set(arguments), {*pair, "output_dir"})
                self.assertEqual(Path(arguments["output_dir"]), output_root)
            else:
                self.assertEqual(set(arguments), set(pair))
            self.assertEqual({name: arguments[name] for name in pair}, pair)
            mask_path = artifact or output_root / "fixture-result" / "mask_label.png"
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            with Image.new("L", size) as image:
                image.putpixel((3, 5), foreground)
                image.save(mask_path)
            payload = self.make_payload(mask_path, backend, size)
            return response(payload, structured=backend != "fotbcd_hybridsiam")

        return invoke

    async def test_supported_backends_return_normalized_mask_and_bound_hashes(self):
        for backend, foreground in ((name, label) for name in TOOLS for label in (1, 255)):
            with self.subTest(backend=backend, foreground=foreground):
                work = self.new_work()
                invoke = self.fake_detector(work, backend, foreground=foreground)
                result = await self.detect(invoke, work=work, backend=backend)
                mask = result["mask"]
                self.assertIsInstance(mask, Path)
                self.assertTrue(mask.resolve().is_relative_to(work))
                self.assertEqual(result["backend"], backend)
                self.assertEqual(result["before_sha256"], file_hash(self.before))
                self.assertEqual(result["after_sha256"], file_hash(self.after))
                self.assertEqual(result["checkpoint_sha256"], self.checkpoint_hash)
                self.assertEqual(result["mask_sha256"], file_hash(mask))
                with Image.open(mask) as image:
                    self.assertEqual((image.format, image.mode, image.size), ("PNG", "L", GRID))
                    self.assertEqual(image.getpixel((3, 5)), 1)
                    self.assertEqual(image.histogram()[:2], [GRID[0] * GRID[1] - 1, 1])

    async def test_rejects_noncanonical_raw_png_before_saving_a_mask(self):
        exif = Image.Exif()
        exif[274] = 6
        cases = (
            ("one_frame_apng", "L", {"save_all": True, "duration": 100}),
            ("two_frame_apng", "L", {"save_all": True, "duration": 100,
                                    "append_images": [Image.new("L", GRID, 255)]}),
            ("transparent_gray", "L", {"transparency": 0}),
            ("indexed_palette", "P", {}),
            ("rotated_exif", "L", {"exif": exif}),
            ("sixteen_bit_gray", "I;16", {}),
        )
        for case, mode, options in cases:
            with self.subTest(case=case):
                work = self.new_work()

                async def invoke(service, tool, arguments):
                    artifact = Path(arguments["output_dir"]) / "mask_label.png"
                    Image.new(mode, GRID, 0).save(artifact, **options)
                    if "apng" in case:
                        self.assertIn(b"acTL", artifact.read_bytes())
                    payload = self.make_payload(artifact, service, GRID)
                    payload["diagnostics"]["changed_pixels"] = 0
                    return response(payload)

                with self.assertRaises(ValueError):
                    await self.detect(invoke, work=work)
                self.assertFalse((work / "mask.png").exists())
                self.assertFalse((work / "detector-receipt.json").exists())

    async def test_is_error_rejects_even_when_error_carries_valid_artifact(self):
        work = self.new_work()
        fake = self.fake_detector(work)

        async def invoke(*args):
            wire = await fake(*args)
            return wire | {"isError": True}

        with self.assertRaises(TECHNICAL_ERROR):
            await self.detect(invoke, work=work)

    async def test_response_without_output_is_rejected(self):
        async def invoke(*args):
            return response({"artifacts": []})

        with self.assertRaises(TECHNICAL_ERROR):
            await self.detect(invoke, work=self.new_work())

    async def test_existing_artifact_outside_private_attempt_is_rejected(self):
        for backend in ("tinycd", "schanger", "fotbcd_hybridsiam"):
            with self.subTest(backend=backend):
                work = self.new_work()
                artifact = self.root / f"external-{backend}.png"
                invoke = self.fake_detector(work, backend, artifact=artifact)
                with self.assertRaises(TECHNICAL_ERROR):
                    await self.detect(invoke, work=work, backend=backend)
                self.assertTrue(artifact.is_file())

    async def test_s2_and_fotbcd_accept_private_external_service_root(self):
        for backend in ("schanger", "fotbcd_hybridsiam"):
            with self.subTest(backend=backend):
                work = self.new_work()
                output_root = self.root / f"{backend}-private"
                output_root.mkdir()
                artifact = output_root / "fixture-result" / "mask_label.png"
                invoke = self.fake_detector(work, backend, artifact=artifact)
                result = await self.detect(invoke, work=work, backend=backend, output_root=output_root)
                self.assertTrue(artifact.is_file())
                self.assertTrue(result["mask"].resolve().is_relative_to(work))
                self.assertEqual(result["mask_sha256"], file_hash(result["mask"]))

    async def test_nonempty_external_service_root_is_rejected_before_calling_tool(self):
        work = self.new_work()
        output_root = self.root / "old-output"
        output_root.mkdir()
        existing = output_root / "prior-result.png"
        with Image.new("L", GRID) as image:
            image.save(existing)

        async def invoke(*args):
            self.fail("detector invoked the tool with a nonempty output root")

        with self.assertRaises(TECHNICAL_ERROR):
            await self.detect(invoke, work=work, backend="schanger", output_root=output_root)
        self.assertTrue(existing.is_file())

    async def test_registered_checkpoint_hash_mismatch_fails_before_invoking(self):
        async def invoke(*args):
            self.fail("detector ran before checking the registered checkpoint hash")

        with self.assertRaises(TECHNICAL_ERROR):
            await self.detect(invoke, work=self.new_work(), checkpoint_hash="0" * 64)

    async def test_tinycd_reported_weight_hash_must_match_registered_checkpoint(self):
        work = self.new_work()
        fake = self.fake_detector(work)

        async def invoke(*args):
            wire = await fake(*args)
            payload = wire["structuredContent"]
            payload["provenance"]["weight_sha256"] = "0" * 64
            return response(payload)

        with self.assertRaises(TECHNICAL_ERROR):
            await self.detect(invoke, work=work)

    async def test_tinycd_receipt_must_match_chronological_inputs(self):
        work = self.new_work()
        fake = self.fake_detector(work)

        async def invoke(*args):
            wire = await fake(*args)
            payload = wire["structuredContent"]
            payload["provenance"]["inputs"] = {
                "image_before": str(self.after), "image_after": str(self.before)
            }
            return response(payload)

        with self.assertRaises(TECHNICAL_ERROR):
            await self.detect(invoke, work=work)

    async def test_input_or_checkpoint_mutation_during_invoke_fails(self):
        for changed in (self.before, self.after, self.checkpoint):
            with self.subTest(changed=changed.name):
                original = changed.read_bytes()
                work = self.new_work()
                fake = self.fake_detector(work)

                async def invoke(*args):
                    wire = await fake(*args)
                    changed.write_bytes(original + b"changed during invoke")
                    return wire

                try:
                    with self.assertRaises(TECHNICAL_ERROR):
                        await self.detect(invoke, work=work)
                finally:
                    changed.write_bytes(original)

    async def test_wrong_mask_grid_and_invalid_labels_are_rejected(self):
        for size, foreground in (((256, 255), 1), (GRID, 2)):
            with self.subTest(size=size, foreground=foreground):
                work = self.new_work()
                invoke = self.fake_detector(work, "schanger", size=size, foreground=foreground)
                with self.assertRaises(TECHNICAL_ERROR):
                    await self.detect(invoke, work=work, backend="schanger")
