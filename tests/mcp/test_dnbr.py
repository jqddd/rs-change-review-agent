from pathlib import Path
import json
import sys
import tempfile
import unittest

import numpy as np
import rasterio
from rasterio.transform import from_origin

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from algorithms.burn_change.inference import compute_dnbr, run_manifest
from scripts.make_dnbr_fixture import create_fixture


class DnbrTests(unittest.TestCase):
    def setUp(self):
        base=ROOT/'work/mcp-temp'
        base.mkdir(parents=True,exist_ok=True)
        temporary=tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name)
        self.manifest=create_fixture(self.root/'fixture')
        self.out=self.root/'out'

    def analyze(self):
        return run_manifest(str(self.manifest),str(self.out))

    def edit_manifest(self, change):
        value=json.loads(self.manifest.read_text());change(value)
        self.manifest.write_text(json.dumps(value),encoding='utf-8')

    def test_formula_direction_and_zero_denominator(self):
        a=np.array([[.6,0]]);b=np.array([[.2,0]])
        before,after,difference,valid=compute_dnbr(a,b,b,a,np.ones(a.shape,bool))
        self.assertAlmostEqual(before[0,0],.5)
        self.assertAlmostEqual(after[0,0],-.5)
        self.assertAlmostEqual(difference[0,0],1)
        self.assertFalse(valid[0,1])
        self.assertTrue(np.isnan(difference[0,1]))

    def test_outputs_grid_validity_labels_and_unique_runs(self):
        first=self.analyze();second=self.analyze()
        self.assertNotEqual(first['run_id'],second['run_id'])
        self.assertEqual(first['diagnostics']['candidate_pixels'],90)
        self.assertEqual(first['diagnostics']['invalid_pixels'],42)
        paths={item['kind']:item['path'] for item in first['artifacts']}
        with rasterio.open(self.manifest.parent/'before.tif') as original, rasterio.open(paths['dnbr']) as difference:
            self.assertEqual(original.crs,difference.crs)
            self.assertEqual(original.transform,difference.transform)
            self.assertEqual(difference.nodata,-9999)
            self.assertAlmostEqual(float(difference.read(1)[12,20]),1,places=5)
        with rasterio.open(paths['mask_label']) as mask:
            values=mask.read(1)
            self.assertEqual(set(np.unique(values)),{0,1,255})
            self.assertEqual(values[8,12],255)  # Invalid QA inside constructed burn.
            self.assertEqual(mask.nodata,255)

    def test_identical_dates_images_have_no_candidates(self):
        with rasterio.open(self.manifest.parent/'before.tif') as dataset:
            values=dataset.read()
        with rasterio.open(self.manifest.parent/'after.tif','r+') as dataset:
            dataset.write(values)
        self.assertEqual(self.analyze()['diagnostics']['candidate_pixels'],0)

    def test_grid_offset_rejected_before_outputs(self):
        with rasterio.open(self.manifest.parent/'after.tif','r+') as dataset:
            dataset.transform=from_origin(500010,4200000,20,20)
        with self.assertRaisesRegex(ValueError,'grids differ'):
            self.analyze()
        self.assertFalse(self.out.exists())

    def test_mixed_processing_level_rejected(self):
        self.edit_manifest(lambda m:m['after'].update(processing_level='toa_reflectance'))
        with self.assertRaisesRegex(ValueError,'same reflectance'):
            self.analyze()

    def test_scale_and_additive_offset_applied_before_normalized_ratio(self):
        for name in ('before','after'):
            with rasterio.open(self.manifest.parent/f'{name}.tif','r+') as dataset:
                values=dataset.read()
                stored=np.where(values==-9999,-9999,(values+.1)*10000).astype(np.float32)
                dataset.write(stored)
        def update(m):
            for phase in ('before','after'):
                for role in ('nir','swir2'):
                    m[phase][role].update(scale=.0001,offset=-.1)
        self.edit_manifest(update)
        result=self.analyze()
        self.assertEqual(result['diagnostics']['candidate_pixels'],90)
        path=next(a['path'] for a in result['artifacts'] if a['kind']=='dnbr')
        with rasterio.open(path) as dataset:
            self.assertAlmostEqual(float(dataset.read(1)[12,20]),1,places=5)

    def test_band_index_cannot_contradict_known_spectral_metadata(self):
        self.edit_manifest(lambda m:m['before']['nir'].update(band=2))
        with self.assertRaisesRegex(ValueError,'contradicts'):
            self.analyze()

    def test_wrong_spectral_band_rejected(self):
        self.edit_manifest(lambda m:(m['before']['nir'].update(band_name='B4'),m['after']['nir'].update(band_name='B4')))
        with self.assertRaisesRegex(ValueError,'band_name'):
            self.analyze()

    def test_missing_explicit_scale_rejected(self):
        self.edit_manifest(lambda m:m['before']['nir'].pop('scale'))
        with self.assertRaisesRegex(ValueError,'scale'):
            self.analyze()

    def test_missing_cloud_quality_mask_rejected(self):
        self.edit_manifest(lambda m:m['after'].pop('valid_mask'))
        with self.assertRaises(ValueError):
            self.analyze()

    def test_scaled_1000_threshold_not_accepted_as_unscaled(self):
        path=self.manifest.parent/'policy.json';value=json.loads(path.read_text());value['dnbr_threshold']=200
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError,'unscaled'):
            self.analyze()

    def test_reverse_time_rejected(self):
        self.edit_manifest(lambda m:m['after'].update(date='2022-01-01'))
        with self.assertRaisesRegex(ValueError,'precede'):
            self.analyze()

    def test_missing_reflectance_data_rejected_as_no_valid_pixels(self):
        with rasterio.open(self.manifest.parent/'after.tif','r+') as dataset:
            dataset.write(np.zeros((2,32,48),dtype=np.float32))
        with self.assertRaisesRegex(ValueError,'No valid'):
            self.analyze()

    def test_unvalidated_policy_cannot_claim_deployment_calibration(self):
        path=self.manifest.parent/'policy.json';value=json.loads(path.read_text());value['calibration_status']='validated'
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError,'experimental'):
            self.analyze()


if __name__=='__main__':
    unittest.main()
