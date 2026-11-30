"""Geospatial/physical-unit safeguards for the T08 flood baseline."""
import copy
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
from algorithms.sar_flood.inference import analyze, smooth_power, to_power
from algorithms.sar_flood.synthetic_fixture import build_fixture


class FloodTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp_root=ROOT/'work/mcp-temp';temp_root.mkdir(parents=True,exist_ok=True)
        cls.temporary=tempfile.TemporaryDirectory(dir=temp_root)
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.fixture=build_fixture(Path(cls.temporary.name)/'fixture')

    def setUp(self):
        temp_root=ROOT/'work/mcp-temp';temp_root.mkdir(parents=True,exist_ok=True)
        temporary=tempfile.TemporaryDirectory(dir=temp_root);self.addCleanup(temporary.cleanup)
        self.out=Path(temporary.name)
        self.manifest=json.loads((self.fixture/'analysis_manifest.json').read_text())

    def call(self,manifest=None):
        path=self.out/'manifest.json';path.write_text(json.dumps(manifest or self.manifest),encoding='utf-8')
        return analyze(str(path),str(self.out/'outputs'))

    def test_synthetic_filters_preserve_georeferencing_and_report_exclusions(self):
        result=self.call();d=result['diagnostics']
        self.assertEqual(d['new_flood_candidate_pixels'],150)
        self.assertEqual(d['excluded_permanent_water_pixels'],64)
        self.assertEqual(d['excluded_pre_event_water_pixels'],50)
        self.assertEqual(d['excluded_slope_pixels'],56)
        self.assertEqual(d['removed_small_component_pixels'],1)
        paths={a['kind']:a['path'] for a in result['artifacts']}
        with rasterio.open(paths['new_flood_candidate']) as image:
            self.assertEqual(str(image.crs),'EPSG:32648')
            self.assertEqual(image.transform,from_origin(500000,2000000,10,10))
            self.assertEqual(image.nodata,255)
            values=image.read(1);self.assertTrue(np.all(values[:5,:5]==255))
            with rasterio.open(self.fixture/'synthetic_expected_candidate.tif') as expected:
                self.assertTrue(np.array_equal(values[values!=255],expected.read(1)[values!=255]))
        with rasterio.open(paths['power_ratio_after_before']) as r, rasterio.open(paths['backscatter_change_db']) as d:
            valid=r.read_masks(1)>0
            np.testing.assert_allclose(d.read(1)[valid],10*np.log10(r.read(1)[valid]),rtol=1e-6,atol=1e-5)

    def test_db_and_linear_power_produce_same_candidates(self):
        db=self.call()
        linear=json.loads((self.fixture/'linear_manifest.json').read_text())
        result=self.call(linear)
        self.assertEqual(db['diagnostics']['new_flood_candidate_pixels'],result['diagnostics']['new_flood_candidate_pixels'])
        first=next(a['path'] for a in db['artifacts'] if a['kind']=='new_flood_candidate')
        second=next(a['path'] for a in result['artifacts'] if a['kind']=='new_flood_candidate')
        with rasterio.open(first) as a,rasterio.open(second) as b:self.assertTrue(np.array_equal(a.read(1),b.read(1)))

    def test_same_signal_has_no_flood_candidate(self):
        self.manifest['after']['path']=self.manifest['before']['path']
        result=self.call();self.assertEqual(result['diagnostics']['new_flood_candidate_pixels'],0)

    def test_missing_auxiliary_rejected_without_output(self):
        del self.manifest['pre_event_water']
        with self.assertRaisesRegex(ValueError,'pre_event_water'):self.call()
        self.assertFalse((self.out/'outputs').exists())

    def test_future_water_reference_rejected(self):
        self.manifest['pre_event_water']['reference_date']='2020-06-14'
        with self.assertRaisesRegex(ValueError,'future'):self.call()

    def test_orbit_mismatch_rejected(self):
        self.manifest['after']['relative_orbit']=36
        with self.assertRaisesRegex(ValueError,'relative_orbit'):self.call()

    def test_db_quotient_policy_is_not_silently_treated_as_power_ratio(self):
        p=json.loads((self.fixture/'policy.json').read_text());p['method']='after_before_db_quotient'
        policy=self.out/'bad_policy.json';policy.write_text(json.dumps(p));self.manifest['policy_profile']=str(policy)
        with self.assertRaisesRegex(ValueError,'method'):self.call()

    def test_shifted_grid_is_rejected(self):
        path=self.out/'shifted.tif'
        with rasterio.open(self.fixture/'after_db.tif') as source:
            profile=source.profile;values=source.read(1)
        profile['transform']=from_origin(500010,2000000,10,10)
        with rasterio.open(path,'w',**profile) as target:target.write(values,1)
        self.manifest['after']['path']=str(path)
        with self.assertRaisesRegex(ValueError,'grid/CRS/transform'):self.call()

    def test_unit_and_amplitude_declarations_are_required(self):
        self.manifest['after']['units']='amplitude'
        with self.assertRaisesRegex(ValueError,'units'):self.call()

    def test_smoothing_is_mask_weighted_and_does_not_leak_nodata(self):
        values=np.ones((9,9));valid=np.ones((9,9),dtype=bool)
        values[4,4]=1e10;valid[4,4]=False
        result,support=smooth_power(values,valid,1,0.5)
        np.testing.assert_allclose(result[support],1.0)
        self.assertFalse(support[4,4])

    def test_asymmetric_nodata_uses_same_smoothing_support_in_both_periods(self):
        values=np.full((80,80),0.01,dtype=np.float32)
        first=values.copy();second=values.copy()
        first[60,60]=10.0;second[60,60]=-9999
        with rasterio.open(self.fixture/'before_power.tif') as source:profile=source.profile
        for name,array,key in [('new_before.tif',first,'before'),('new_after.tif',second,'after')]:
            path=self.out/name
            with rasterio.open(path,'w',**profile) as target:target.write(array,1)
            self.manifest[key]['path']=str(path);self.manifest[key]['units']='sigma0_linear_power'
        policy=json.loads((self.fixture/'policy.json').read_text())
        policy.update(smoothing_radius_pixels=1,smoothing_min_valid_fraction=0.5)
        policy_path=self.out/'smoothing.json';policy_path.write_text(json.dumps(policy))
        self.manifest['policy_profile']=str(policy_path)
        result=self.call()
        self.assertEqual(result['diagnostics']['raw_candidate_pixels'],0)
        self.assertEqual(result['diagnostics']['new_flood_candidate_pixels'],0)

    def test_nonpositive_valid_linear_power_rejected(self):
        with self.assertRaisesRegex(ValueError,'positive'):
            to_power(np.zeros((3,3)),np.ones((3,3),dtype=bool),'sigma0_linear_power')


if __name__=='__main__':unittest.main()
