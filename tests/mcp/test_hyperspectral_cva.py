"""Numerical, good-band and georeferenced T15 contracts; no fake model predictions."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import unittest
import numpy as np
import rasterio
from rasterio.transform import from_origin
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from algorithms.hyperspectral_cva.inference import cva,otsu_threshold,prepare_inputs,run_manifest
from scripts.make_hyperspectral_cva_fixture import create_fixture


class HyperspectralCVATests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory(dir=ROOT/'work/mcp-temp');self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name);self.manifest=create_fixture(self.root/'fixture');self.out=self.root/'out'
    def prepare(self):return prepare_inputs(str(self.manifest))
    def analyze(self):return run_manifest(str(self.manifest),str(self.out))
    def edit(self,callback):
        m=json.loads(self.manifest.read_text());callback(m);self.manifest.write_text(json.dumps(m),encoding='utf-8')
    def policy(self,callback=None):
        path=self.manifest.parent/'policy.json';p=json.loads(path.read_text())
        if callback:callback(p);path.write_text(json.dumps(p),encoding='utf-8')
        return p
    def test_euclidean_magnitude_and_signed_components(self):
        before=np.zeros((8,2,3));after=before.copy();after[0]=.03;after[1]=-.04
        r=cva(before,after,np.ones((2,3),bool),self.policy())
        np.testing.assert_allclose(r['magnitude'],.05);np.testing.assert_allclose(r['difference'][1],-.04)
        self.assertEqual(int((r['mask']==1).sum()),0)
    def test_good_band_intersection_and_common_validity(self):
        d=self.prepare();self.assertEqual(d['before'].shape,(13,48,64))
        self.assertEqual(d['excluded_band_ids'],['B003','B010','B012'])
        self.assertEqual(int((~d['valid']).sum()),36)
    def test_formula_otsu_and_known_candidate_pixels(self):
        r=self.analyze();self.assertEqual(r['diagnostics']['candidate_pixels'],170)
        self.assertEqual(r['diagnostics']['retained_band_count'],13)
        self.assertEqual(r['diagnostics']['invalid_pixels'],36)
        self.assertFalse(r['diagnostics']['threshold']['degenerate_fallback_reason'])
    def test_known_histogram_otsu_separates_two_levels(self):
        threshold=otsu_threshold(np.r_[np.zeros(100),np.ones(20)])
        self.assertTrue(0<threshold<1)
    def test_identical_pair_has_no_changes(self):
        with rasterio.open(self.manifest.parent/'before.tif') as d:values=d.read()
        with rasterio.open(self.manifest.parent/'after.tif','r+') as d:d.write(values)
        r=self.analyze();self.assertEqual(r['diagnostics']['candidate_pixels'],0)
        self.assertEqual(r['diagnostics']['threshold']['degenerate_fallback_reason'],'insufficient_dynamic_range')
    def test_uniform_significant_change_uses_floor_without_forced_split(self):
        a=np.full((8,10,10),.2);b=a+.1
        r=cva(a,b,np.ones((10,10),bool),self.policy())
        self.assertEqual(int((r['mask']==1).sum()),100)
        self.assertEqual(r['threshold']['degenerate_fallback_reason'],'insufficient_dynamic_range')
    def test_weak_low_variance_difference_not_forced_to_change(self):
        a=np.full((8,10,10),.2);b=a+.001
        r=cva(a,b,np.ones((10,10),bool),self.policy())
        self.assertEqual(int((r['mask']==1).sum()),0)
    def test_insufficient_otsu_samples_have_recorded_fallback(self):
        a=np.zeros((8,2,3));b=a.copy();b[:,0,0]=.1
        r=cva(a,b,np.ones((2,3),bool),self.policy())
        self.assertEqual(r['threshold']['degenerate_fallback_reason'],'insufficient_valid_samples')
        self.assertEqual(int((r['mask']==1).sum()),1)
    def test_bad_band_large_changes_cannot_create_candidates(self):
        r=self.analyze();p=next(x['path'] for x in r['artifacts'] if x['kind']=='mask_label')
        with rasterio.open(p) as d:self.assertEqual(int(d.read(1)[20:24,20:24].sum()),0)
    def test_nodata_only_in_excluded_bad_band_does_not_mask_good_spectrum(self):
        with rasterio.open(self.manifest.parent/'before.tif','r+') as d:
            a=d.read(3);a[25,25]=-9999;d.write(a,3)
        self.assertTrue(self.prepare()['valid'][25,25])
    def test_geotiff_grid_nodata_signed_components_and_unique_outputs(self):
        snapshot={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.manifest.parent.iterdir() if p.is_file()}
        a=self.analyze();b=self.analyze();self.assertNotEqual(a['run_id'],b['run_id'])
        paths={x['kind']:x['path'] for x in a['artifacts']}
        with rasterio.open(self.manifest.parent/'before.tif') as src:
            with rasterio.open(paths['spectral_difference']) as d:
                self.assertEqual(d.count,13);self.assertEqual(d.crs,src.crs);self.assertEqual(d.transform,src.transform)
                self.assertAlmostEqual(float(d.read(1)[29,41]),-.08,places=6);self.assertEqual(d.nodata,-9999)
            with rasterio.open(paths['mask_label']) as d:
                self.assertEqual(set(np.unique(d.read(1))),{0,1,255});self.assertEqual(d.nodata,255)
        self.assertEqual(snapshot,{p:hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot})
    def test_storage_scale_and_offset_restore_same_physical_differences(self):
        original=self.prepare()
        for phase in ('before','after'):
            with rasterio.open(self.manifest.parent/f'{phase}.tif','r+') as d:
                a=d.read();d.write(np.where(a==-9999,-9999,(a+.1)*10000).astype(np.float32))
        def update(m):
            for phase in ('before','after'):
                for item in m[phase]['bands']:item.update(scale=.0001,offset=-.1)
        self.edit(update);updated=self.prepare()
        np.testing.assert_allclose(updated['before'][:,updated['valid']],original['before'][:,original['valid']],atol=1e-7)
        self.assertEqual(self.analyze()['diagnostics']['candidate_pixels'],170)
    def test_mismatched_wavelength_rejected(self):
        self.edit(lambda m:m['after']['bands'][0].update(wavelength_nm=451))
        with self.assertRaisesRegex(ValueError,'wavelength'):self.prepare()
    def test_mismatched_bandwidth_rejected(self):
        self.edit(lambda m:m['after']['bands'][0].update(fwhm_nm=11))
        with self.assertRaisesRegex(ValueError,'fwhm'):self.prepare()
    def test_micrometre_values_cannot_be_mislabelled_as_nm(self):
        def update(m):
            for phase in ('before','after'):
                for band in m[phase]['bands']:band['wavelength_nm']/=1000
        self.edit(update)
        with self.assertRaisesRegex(ValueError,'wavelength_nm'):self.prepare()
    def test_unsorted_wavelengths_rejected(self):
        self.edit(lambda m:m['before']['bands'].reverse())
        with self.assertRaisesRegex(ValueError,'increasing'):self.prepare()
    def test_rgb_band_count_rejected(self):
        self.edit(lambda m:m['before'].update(bands=m['before']['bands'][:3]))
        with self.assertRaisesRegex(ValueError,'not RGB'):self.prepare()
    def test_wrong_sensor_type_rejected(self):
        self.edit(lambda m:m['before'].update(sensor_type='SAR'))
        with self.assertRaisesRegex(ValueError,'hyperspectral'):self.prepare()
    def test_wrong_reflectance_unit_rejected(self):
        self.edit(lambda m:m['before']['bands'][0].update(unit='raw_dn'))
        with self.assertRaisesRegex(ValueError,'unit'):self.prepare()
    def test_missing_explicit_scale_rejected(self):
        self.edit(lambda m:m['before']['bands'][0].pop('scale'))
        with self.assertRaisesRegex(ValueError,'scale'):self.prepare()
    def test_harmonization_identity_must_match(self):
        self.edit(lambda m:m['after'].update(radiometric_harmonization_id='different'))
        with self.assertRaisesRegex(ValueError,'harmonization'):self.prepare()
    def test_datewise_zscore_not_silently_applied(self):
        self.edit(lambda m:m.update(normalization={'method':'per_date_zscore'}))
        with self.assertRaisesRegex(ValueError,'standardization'):self.prepare()
    def test_missing_good_band_policy_rejected(self):
        self.edit(lambda m:m.pop('band_policy'))
        with self.assertRaisesRegex(ValueError,'good-band'):self.prepare()
    def test_too_few_good_bands_rejected(self):
        def update(m):
            for item in m['after']['bands'][5:]:item['good_band']=False
        self.edit(update)
        with self.assertRaisesRegex(ValueError,'eight'):self.prepare()
    def test_numerical_bad_band_flags_rejected(self):
        self.edit(lambda m:m['before']['bands'][0].update(good_band=1))
        with self.assertRaisesRegex(ValueError,'bool good_band'):self.prepare()
    def test_shifted_grid_rejected_before_outputs(self):
        with rasterio.open(self.manifest.parent/'after.tif','r+') as d:d.transform=from_origin(500030,3200000,30,30)
        with self.assertRaisesRegex(ValueError,'grids differ'):self.analyze()
        self.assertFalse(self.out.exists())
    def test_all_invalid_quality_rejected(self):
        with rasterio.open(self.manifest.parent/'before_valid.tif','r+') as d:d.write(np.zeros((48,64),np.uint8),1)
        with self.assertRaisesRegex(ValueError,'No jointly valid'):self.prepare()
    def test_nonbinary_quality_rejected(self):
        with rasterio.open(self.manifest.parent/'before_valid.tif','r+') as d:
            q=d.read(1);q[1,1]=2;d.write(q,1)
        with self.assertRaisesRegex(ValueError,'binary'):self.prepare()
    def test_valid_reflectance_out_of_supported_range_rejected(self):
        with rasterio.open(self.manifest.parent/'before.tif','r+') as d:
            a=d.read(1);a[25,25]=3000;d.write(a,1)
        with self.assertRaisesRegex(ValueError,'reflectance outside'):self.prepare()
    def test_reverse_dates_rejected(self):
        self.edit(lambda m:m['after'].update(date='2022-01-01'))
        with self.assertRaisesRegex(ValueError,'precede'):self.prepare()
    def test_policy_cannot_claim_calibration(self):
        self.policy(lambda p:p.update(calibration_status='validated'))
        with self.assertRaisesRegex(ValueError,'experimental'):self.prepare()
    def test_fixed_threshold_preserved_and_recorded(self):
        self.policy(lambda p:p.update(threshold_strategy='fixed',fixed_threshold=.2))
        r=self.analyze();self.assertEqual(r['diagnostics']['candidate_pixels'],56)
        self.assertEqual(r['diagnostics']['threshold']['actual_threshold'],.2)
    def test_relative_manifest_rejected(self):
        with self.assertRaisesRegex(ValueError,'absolute'):prepare_inputs('analysis_manifest.json')


if __name__=='__main__':unittest.main()
