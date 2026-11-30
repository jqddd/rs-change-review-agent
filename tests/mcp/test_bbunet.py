"""T10 input/output contracts. Mocked predictions are not model accuracy evidence."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from algorithms.bbunet.inference import prepare_inputs, run_manifest
from scripts.make_bbunet_fixture import create_fixture


class ExplicitMockBackend:
    """Deterministic I/O fixture only. Does not stand in for BBUnet validation."""
    def predict(self, before, after, terrain):
        if before.shape != (12, 256, 256) or after.shape != before.shape or terrain.shape != (4, 256, 256):
            raise AssertionError('Mock received an unexpected normalized model input')
        values = np.full((256, 256), .25, dtype=np.float32)
        values[80:128, 96:160] = .75
        return values

    def provenance(self):
        return {'device': 'cpu', 'checkpoint_sha256': 'synthetic_mock_only',
                'algorithm': 'explicit_contract_mock_not_bbunet', 'real_model_executed': False}


class BBUnetContractTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / 'work/mcp-temp'
        base.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = create_fixture(self.root / 'fixture')
        self.out = self.root / 'outputs'

    def prepare(self):
        return prepare_inputs(str(self.manifest))

    def edit(self, callback):
        value = json.loads(self.manifest.read_text(encoding='utf-8'))
        callback(value)
        self.manifest.write_text(json.dumps(value), encoding='utf-8')

    def policy(self, callback):
        path = self.manifest.parent / 'policy.json'
        value = json.loads(path.read_text(encoding='utf-8'))
        callback(value)
        path.write_text(json.dumps(value), encoding='utf-8')

    def test_model_inputs_follow_official_scale_and_half_angle_aspect(self):
        value = self.prepare()
        self.assertEqual(value['before'].shape, (12, 256, 256))
        self.assertEqual(value['after'].shape, (12, 256, 256))
        self.assertEqual(value['terrain'].shape, (4, 256, 256))
        self.assertAlmostEqual(float(value['before'][0, 128, 128]), .0564, places=6)
        self.assertAlmostEqual(float(value['terrain'][0, 128, 128]), 1384 / 3000, places=6)
        self.assertAlmostEqual(float(value['terrain'][1, 128, 128]), 25 / 90, places=6)
        # Original code uses aspect*pi/360, not the usual full-angle sin/cos.
        self.assertAlmostEqual(float(value['terrain'][2, 128, 128]), 1, places=6)
        self.assertAlmostEqual(float(value['terrain'][3, 128, 128]), .5, places=6)
        self.assertTrue(np.isfinite(value['before']).all())
        self.assertTrue(np.isfinite(value['after']).all())
        self.assertTrue(np.isfinite(value['terrain']).all())

    def test_joint_validity_includes_all_spectral_qa_and_terrain_inputs(self):
        value = self.prepare()
        self.assertEqual(value['valid'].shape, (256, 256))
        self.assertEqual(int((~value['valid']).sum()), 198)
        self.assertFalse(value['valid'][0, 0])
        self.assertFalse(value['valid'][100, 100])
        self.assertFalse(value['valid'][255, 255])
        self.assertFalse(value['valid'][200, 4])
        self.assertTrue(value['valid'][128, 128])

    def test_scale_and_offset_are_applied_before_model_normalization(self):
        original = self.prepare()
        for name in ['before', 'after']:
            with rasterio.open(self.manifest.parent / f'{name}.tif', 'r+') as dataset:
                values = dataset.read()
                # Store physical-reflectance minus .1; manifest restores the offset.
                stored = np.where(values == -9999, -9999, values * .0001 - .1)
                dataset.write(stored.astype(np.float32))
        def update(value):
            for phase in ['before', 'after']:
                for band in value[phase]['bands']:
                    band.update(scale=1, offset=.1)
        self.edit(update)
        updated = self.prepare()
        np.testing.assert_allclose(original['before'], updated['before'], rtol=0, atol=1e-7)
        np.testing.assert_allclose(original['after'], updated['after'], rtol=0, atol=1e-7)
        np.testing.assert_array_equal(original['valid'], updated['valid'])

    def test_relative_top_level_manifest_is_rejected(self):
        with self.assertRaises(ValueError):
            prepare_inputs('analysis_manifest.json')

    def test_missing_terrain_is_not_silently_replaced_by_zeros(self):
        self.edit(lambda value: value.pop('terrain'))
        with self.assertRaises(ValueError):
            self.prepare()

    def test_missing_terrain_aspect_is_rejected(self):
        self.edit(lambda value: value['terrain'].pop('aspect'))
        with self.assertRaises(ValueError):
            self.prepare()

    def test_ordinary_sin_cos_terrain_encoding_is_rejected(self):
        self.edit(lambda value: value['terrain'].update(aspect_encoding='standard_sin_cos'))
        with self.assertRaises(ValueError):
            self.prepare()

    def test_flat_minus_one_aspect_requires_explicit_invalid_mask(self):
        with rasterio.open(self.manifest.parent / 'terrain.tif', 'r+') as dataset:
            values = dataset.read(3)
            values[128, 128] = -1
            dataset.write(values, 3)
        with self.assertRaisesRegex(ValueError, 'aspect'):
            self.prepare()

    def test_quality_mask_can_exclude_undefined_flat_aspect(self):
        with rasterio.open(self.manifest.parent / 'terrain.tif', 'r+') as dataset:
            values = dataset.read(3)
            values[128, 128] = -1
            dataset.write(values, 3)
        with rasterio.open(self.manifest.parent / 'terrain_valid.tif', 'r+') as dataset:
            values = dataset.read(1)
            values[128, 128] = 0
            dataset.write(values, 1)
        result = self.prepare()
        self.assertFalse(result['valid'][128, 128])
        np.testing.assert_array_equal(result['terrain'][:, 128, 128], 0)

    def test_missing_quality_mask_is_rejected(self):
        self.edit(lambda value: value['after'].pop('valid_mask'))
        with self.assertRaises(ValueError):
            self.prepare()

    def test_nonbinary_quality_mask_is_rejected(self):
        with rasterio.open(self.manifest.parent / 'after_valid.tif', 'r+') as dataset:
            values = dataset.read(1)
            values[40, 40] = 2
            dataset.write(values, 1)
        with self.assertRaises(ValueError):
            self.prepare()

    def test_all_invalid_quality_is_rejected(self):
        with rasterio.open(self.manifest.parent / 'after_valid.tif', 'r+') as dataset:
            dataset.write(np.zeros((256, 256), dtype=np.uint8), 1)
        with self.assertRaises(ValueError):
            self.prepare()

    def test_band_order_must_match_task_checkpoint(self):
        self.edit(lambda value: value['before']['bands'].reverse())
        with self.assertRaises(ValueError):
            self.prepare()

    def test_band_index_cannot_contradict_spectral_metadata(self):
        self.edit(lambda value: value['before']['bands'][0].update(band=2))
        with self.assertRaises(ValueError):
            self.prepare()

    def test_missing_explicit_scale_is_rejected(self):
        self.edit(lambda value: value['before']['bands'][0].pop('scale'))
        with self.assertRaises(ValueError):
            self.prepare()

    def test_wrong_spectral_unit_is_rejected(self):
        self.edit(lambda value: value['after']['bands'][0].update(unit='raw_dn_unspecified'))
        with self.assertRaises(ValueError):
            self.prepare()

    def test_wrong_dem_unit_is_rejected(self):
        self.edit(lambda value: value['terrain']['elevation'].update(unit='foot'))
        with self.assertRaises(ValueError):
            self.prepare()

    def test_mixed_processing_levels_are_rejected(self):
        self.edit(lambda value: value['after'].update(processing_level='L1C'))
        with self.assertRaises(ValueError):
            self.prepare()

    def test_event_must_be_between_before_and_after(self):
        self.edit(lambda value: value.update(event_date='2023-06-01'))
        with self.assertRaises(ValueError):
            self.prepare()

    def test_shifted_grid_is_rejected_before_any_inference(self):
        with rasterio.open(self.manifest.parent / 'after.tif', 'r+') as dataset:
            dataset.transform = from_origin(500010, 3200000, 10, 10)
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse(self.out.exists())

    def test_wrong_resolution_is_rejected(self):
        # Change every grid together: mutual alignment alone is not enough.
        for path in self.manifest.parent.glob('*.tif'):
            with rasterio.open(path, 'r+') as dataset:
                dataset.transform = from_origin(500000, 3200000, 20, 20)
        with self.assertRaises(ValueError):
            self.prepare()

    def test_experimental_policy_cannot_claim_calibration(self):
        self.policy(lambda value: value.update(calibration_status='validated'))
        with self.assertRaises(ValueError):
            self.prepare()

    def test_probability_policy_must_stay_in_probability_units(self):
        self.policy(lambda value: value.update(probability_threshold=50))
        with self.assertRaises(ValueError):
            self.prepare()

    def test_mocked_output_pipeline_preserves_grid_nodata_and_input_files(self):
        hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in self.manifest.parent.iterdir() if path.is_file()}
        with patch('algorithms.bbunet.inference.backend.get_backend', return_value=ExplicitMockBackend()):
            first = run_manifest(str(self.manifest), str(self.out))
            second = run_manifest(str(self.manifest), str(self.out))
        self.assertNotEqual(first['run_id'], second['run_id'])
        self.assertEqual(first['diagnostics']['candidate_pixels'], 3008)
        self.assertEqual(first['diagnostics']['invalid_pixels'], 198)
        self.assertEqual(first['diagnostics']['valid_pixels'], 256 * 256 - 198)
        paths = {item['kind']: Path(item['path']) for item in first['artifacts']}
        second_paths = {Path(item['path']) for item in second['artifacts']}
        self.assertFalse(set(paths.values()) & second_paths)
        for path in paths.values():
            self.assertTrue(path.is_absolute() and path.is_file())
            self.assertTrue(path.is_relative_to(self.out))
        with rasterio.open(self.manifest.parent / 'before.tif') as source:
            source_grid = (source.crs, source.transform, source.width, source.height)
        for name in ['mask_label', 'landslide_probability', 'valid_mask']:
            with rasterio.open(paths[name]) as dataset:
                self.assertEqual((dataset.crs, dataset.transform, dataset.width, dataset.height), source_grid)
                if name == 'mask_label':
                    values = dataset.read(1)
                    self.assertEqual(set(np.unique(values)), {0, 1, 255})
                    self.assertEqual(dataset.nodata, 255)
                    self.assertEqual(values[100, 100], 255)
                elif name == 'landslide_probability':
                    self.assertEqual(dataset.nodata, -9999)
                    self.assertEqual(float(dataset.read(1)[100, 100]), -9999)
                    self.assertEqual(float(dataset.read(1)[90, 100]), .75)
        self.assertEqual(first['provenance']['checkpoint_sha256'], 'synthetic_mock_only')
        record = json.loads(paths['run_record'].read_text(encoding='utf-8'))
        self.assertEqual(record['run_id'], first['run_id'])
        self.assertEqual(record['provenance']['source']['kind'], 'synthetic')
        self.assertEqual(hashes, {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in hashes})

    def test_bad_backend_probability_is_rejected_before_output_creation(self):
        fake = ExplicitMockBackend()
        fake.predict = lambda *_: np.full((256, 256), np.nan, dtype=np.float32)
        with patch('algorithms.bbunet.inference.backend.get_backend', return_value=fake):
            with self.assertRaises(RuntimeError):
                run_manifest(str(self.manifest), str(self.out))
        self.assertFalse(self.out.exists())

    def test_threshold_equality_is_negative_like_author_example(self):
        fake = ExplicitMockBackend()
        fake.predict = lambda *_: np.full((256, 256), .5, dtype=np.float32)
        with patch('algorithms.bbunet.inference.backend.get_backend', return_value=fake):
            result = run_manifest(str(self.manifest), str(self.out))
        self.assertEqual(result['diagnostics']['candidate_pixels'], 0)
        self.assertEqual(result['diagnostics']['threshold_comparison'], 'strict_greater_than')

    def test_input_rejection_happens_before_loading_checkpoint(self):
        self.edit(lambda value: value.pop('terrain'))
        with patch('algorithms.bbunet.inference.backend.get_backend') as factory:
            with self.assertRaises(ValueError):
                run_manifest(str(self.manifest), str(self.out))
        factory.assert_not_called()
        self.assertFalse(self.out.exists())


if __name__ == '__main__':
    unittest.main()
