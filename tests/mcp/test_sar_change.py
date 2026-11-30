"""Meaningful numerical/metadata tests for the T12 SAR research baseline."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import rasterio
from rasterio.transform import from_origin

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from algorithms.sar_change.inference import detect_changes,otsu_threshold,run_manifest,to_db
from scripts.make_sar_change_fixture import create_fixture


class SARChangeTests(unittest.TestCase):
    def setUp(self):
        base=ROOT/'work/mcp-temp';base.mkdir(parents=True,exist_ok=True)
        temporary=tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name)
        self.manifest=create_fixture(self.root/'fixture')
        self.out=self.root/'outputs'

    def run_analysis(self):
        return run_manifest(str(self.manifest),str(self.out))

    def edit(self,callback):
        value=json.loads(self.manifest.read_text());callback(value)
        self.manifest.write_text(json.dumps(value),encoding='utf-8')

    def policy(self,callback=None):
        path=self.manifest.parent/'policy.json'
        value=json.loads(path.read_text())
        if callback:
            callback(value);path.write_text(json.dumps(value),encoding='utf-8')
        return value

    def test_physical_log_ratio_and_db_difference_agree(self):
        before=np.array([[.1,1,10]],dtype=np.float64)
        after=np.array([[.4,.25,10]],dtype=np.float64)
        a,av=to_db(before,np.ones(before.shape,bool),'linear_power')
        b,bv=to_db(after,np.ones(after.shape,bool),'linear_power')
        np.testing.assert_allclose(b-a,10*np.log10(after/before),rtol=0,atol=1e-12)
        np.testing.assert_array_equal(av,bv)

    def test_otsu_two_levels_separates_known_classes(self):
        values=np.r_[np.zeros(100),np.full(20,10)]
        threshold=otsu_threshold(values)
        self.assertTrue(0<threshold<10)
        self.assertEqual(int((values>threshold).sum()),20)

    def test_otsu_constant_does_not_invent_a_split(self):
        self.assertIsNone(otsu_threshold(np.zeros(100)))
        result=detect_changes(np.zeros((10,10)),np.ones((10,10),bool),self.policy())
        self.assertEqual(int((result['mask']==1).sum()),0)
        self.assertEqual(result['threshold']['degenerate_otsu_fallback_reason'],'insufficient_dynamic_range')

    def test_low_variance_noise_is_below_explicit_floor(self):
        noise=np.linspace(-.2,.2,100).reshape(10,10)
        result=detect_changes(noise,np.ones((10,10),bool),self.policy())
        self.assertEqual(int((result['mask']==1).sum()),0)

    def test_strong_uniform_shift_uses_logged_floor_fallback(self):
        result=detect_changes(np.full((10,10),6),np.ones((10,10),bool),self.policy())
        self.assertEqual(int((result['mask']==1).sum()),100)
        self.assertEqual(result['threshold']['actual_threshold_db'],2)
        self.assertIsNotNone(result['threshold']['degenerate_otsu_fallback_reason'])

    def test_insufficient_samples_is_explicit_fallback(self):
        result=detect_changes(np.array([[0.,8.]]),np.array([[True,True]]),self.policy())
        self.assertEqual(result['threshold']['degenerate_otsu_fallback_reason'],'insufficient_valid_samples')

    def test_fixed_threshold_direction_and_strict_equality(self):
        policy=self.policy();policy.update(threshold_strategy='fixed',fixed_threshold_db=3,direction='increase')
        values=np.array([[-4,-3,0,3,4]],float)
        result=detect_changes(values,np.ones(values.shape,bool),policy)
        np.testing.assert_array_equal(result['mask'],[[0,0,0,0,1]])
        policy['direction']='decrease'
        np.testing.assert_array_equal(detect_changes(values,np.ones(values.shape,bool),policy)['mask'],[[1,0,0,0,0]])

    def test_fixture_outputs_geometry_validity_and_signed_counts(self):
        inputs={path:hashlib.sha256(path.read_bytes()).hexdigest() for path in self.manifest.parent.iterdir() if path.is_file()}
        first=self.run_analysis();second=self.run_analysis()
        self.assertNotEqual(first['run_id'],second['run_id'])
        diagnostic=first['diagnostics']
        self.assertEqual(diagnostic['candidate_pixels'],210)
        self.assertEqual(diagnostic['increase_pixels'],114)
        self.assertEqual(diagnostic['decrease_pixels'],96)
        self.assertEqual(diagnostic['invalid_pixels'],36)
        output={item['kind']:item['path'] for item in first['artifacts']}
        with rasterio.open(self.manifest.parent/'before.tif') as reference:
            grid=(reference.width,reference.height,reference.crs,reference.transform)
        for kind in ('signed_change_db','change_magnitude_db','mask_label','direction_label','valid_mask'):
            with rasterio.open(output[kind]) as dataset:
                self.assertEqual((dataset.width,dataset.height,dataset.crs,dataset.transform),grid)
        with rasterio.open(output['mask_label']) as dataset:
            mask=dataset.read(1)
            self.assertEqual(dataset.nodata,255)
            self.assertEqual(set(np.unique(mask)),{0,1,255})
            self.assertEqual(mask[10,8],255)
        with rasterio.open(output['signed_change_db']) as dataset:
            self.assertEqual(dataset.read(1)[15,10],6)
            self.assertEqual(dataset.read(1)[30,45],-8)
        self.assertEqual(inputs,{path:hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs})

    def test_real_raster_linear_and_db_units_equivalent(self):
        first=self.run_analysis()
        for name in ('before','after'):
            with rasterio.open(self.manifest.parent/f'{name}.tif','r+') as dataset:
                values=dataset.read(1)
                dataset.write(np.where(values==-9999,-9999,10**(values/10)).astype(np.float32),1)
        self.edit(lambda m:[m[name].update(units='linear_power') for name in ('before','after')])
        second=self.run_analysis()
        self.assertEqual(first['diagnostics']['candidate_pixels'],second['diagnostics']['candidate_pixels'])
        def difference(result):
            path=next(a['path'] for a in result['artifacts'] if a['kind']=='signed_change_db')
            with rasterio.open(path) as dataset:return dataset.read(1)
        np.testing.assert_allclose(difference(first),difference(second),rtol=0,atol=1e-5)

    def test_raster_scale_and_offset_are_explicit(self):
        for name in ('before','after'):
            with rasterio.open(self.manifest.parent/f'{name}.tif','r+') as dataset:
                values=dataset.read(1)
                dataset.write(np.where(values==-9999,-9999,(values-1)/2).astype(np.float32),1)
        self.edit(lambda m:[m[name].update(scale=2,offset=1) for name in ('before','after')])
        self.assertEqual(self.run_analysis()['diagnostics']['candidate_pixels'],210)

    def test_mixed_declared_power_and_db_still_use_same_physical_quantity(self):
        with rasterio.open(self.manifest.parent/'after.tif','r+') as dataset:
            values=dataset.read(1)
            dataset.write((10**(values/10)).astype(np.float32),1)
        self.edit(lambda m:m['after'].update(units='linear_power'))
        self.assertEqual(self.run_analysis()['diagnostics']['candidate_pixels'],210)

    def test_unreasonable_db_range_rejects_unmarked_nodata_or_wrong_units(self):
        with rasterio.open(self.manifest.parent/'after.tif','r+') as dataset:
            values=dataset.read(1);values[20,20]=-999;dataset.write(values,1)
        with self.assertRaisesRegex(ValueError,'sanity range'):
            self.run_analysis()

    def test_nonpositive_linear_power_is_invalid_not_change(self):
        self.edit(lambda m:[m[name].update(units='linear_power') for name in ('before','after')])
        with self.assertRaisesRegex(ValueError,'No valid'):
            self.run_analysis()
        self.assertFalse(self.out.exists())

    def test_no_change_rasters_produce_no_candidates(self):
        with rasterio.open(self.manifest.parent/'before.tif') as dataset:values=dataset.read(1)
        with rasterio.open(self.manifest.parent/'after.tif','r+') as dataset:dataset.write(values,1)
        result=self.run_analysis()
        self.assertEqual(result['diagnostics']['candidate_pixels'],0)

    def test_polarization_mismatch_is_rejected(self):
        self.edit(lambda m:m['after'].update(polarization='VH'))
        with self.assertRaisesRegex(ValueError,'polarization'):self.run_analysis()

    def test_orbit_mismatch_is_rejected(self):
        self.edit(lambda m:m['after'].update(relative_orbit=45))
        with self.assertRaisesRegex(ValueError,'relative_orbit'):self.run_analysis()

    def test_calibration_mismatch_is_rejected(self):
        self.edit(lambda m:m['after'].update(calibration='gamma0'))
        with self.assertRaisesRegex(ValueError,'calibration'):self.run_analysis()

    def test_raw_amplitude_or_dn_units_are_rejected(self):
        self.edit(lambda m:m['before'].update(units='amplitude'))
        with self.assertRaisesRegex(ValueError,'units'):self.run_analysis()

    def test_uncalibrated_sar_is_rejected(self):
        self.edit(lambda m:m['before'].update(radiometric_calibrated=False))
        with self.assertRaisesRegex(ValueError,'calibrated'):self.run_analysis()

    def test_reverse_date_is_rejected(self):
        self.edit(lambda m:m['after'].update(date='2023-06-01'))
        with self.assertRaisesRegex(ValueError,'precede'):self.run_analysis()

    def test_missing_quality_mask_is_rejected(self):
        self.edit(lambda m:m['after'].pop('valid_mask'))
        with self.assertRaisesRegex(ValueError,'valid_mask'):self.run_analysis()

    def test_nonbinary_quality_mask_is_rejected(self):
        with rasterio.open(self.manifest.parent/'after_valid.tif','r+') as dataset:
            values=dataset.read(1);values[12,12]=2;dataset.write(values,1)
        with self.assertRaisesRegex(ValueError,'0/1'):self.run_analysis()

    def test_misaligned_grid_is_rejected_before_outputs(self):
        with rasterio.open(self.manifest.parent/'after.tif','r+') as dataset:
            dataset.transform=from_origin(500010,3200000,10,10)
        with self.assertRaisesRegex(ValueError,'grids differ'):self.run_analysis()
        self.assertFalse(self.out.exists())

    def test_policy_cannot_claim_calibrated_accuracy(self):
        self.policy(lambda p:p.update(calibration_status='validated'))
        with self.assertRaisesRegex(ValueError,'experimental'):self.run_analysis()

    def test_otsu_cannot_silently_disable_noise_floor(self):
        self.policy(lambda p:p.update(minimum_change_db=0))
        with self.assertRaisesRegex(ValueError,'minimum_change_db'):self.run_analysis()

    def test_prepared_nisar_profile_uses_same_math_without_hdf_claim(self):
        self.edit(lambda m:[m[name].update(sensor='NISAR',instrument_mode='LSAR',frequency_band='L',
            polarization='HV',calibration='gamma0',geometry_id='synthetic-nisar-grid') for name in ('before','after')])
        result=self.run_analysis()
        self.assertEqual(result['diagnostics']['candidate_pixels'],210)
        self.assertFalse(result['provenance']['source_pipeline_equivalence'])


if __name__=='__main__':
    unittest.main()
