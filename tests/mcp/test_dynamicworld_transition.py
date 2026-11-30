"""T06 candidate semantics, raster integrity and temporal-policy failure cases."""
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
from algorithms.dynamicworld_transition.fixtures import make_fixture
from algorithms.dynamicworld_transition.inference import run_analysis, sha256


class DynamicWorldTransitionTests(unittest.TestCase):
    def setUp(self):
        base=ROOT/'work/mcp-temp';base.mkdir(parents=True,exist_ok=True)
        temporary=tempfile.TemporaryDirectory(dir=base);self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name);self.manifest=make_fixture(self.root/'inputs')

    def read_manifest(self):
        return json.loads(self.manifest.read_text())

    def write_manifest(self,value):
        self.manifest.write_text(json.dumps(value,indent=2),encoding='utf-8')

    def run_analysis(self):
        return run_analysis(str(self.manifest),str(self.root/'out'))

    def artifact(self,result,kind):
        return next(a for a in result['artifacts'] if a['kind']==kind)

    def test_candidate_harvest_transient_existing_built_and_cloud_cases(self):
        result=self.run_analysis()
        self.assertEqual(result['diagnostics']['candidate_pixels'],16)
        self.assertEqual(result['diagnostics']['invalid_or_insufficient_pixels'],32)
        with rasterio.open(self.artifact(result,'candidate_mask')['path']) as dataset:
            actual=dataset.read(1)
            self.assertEqual(dataset.crs.to_string(),'EPSG:32649')
            self.assertEqual(dataset.transform,from_origin(500000,3000000,10,10))
            self.assertEqual(dataset.nodata,255)
            self.assertEqual(dataset.dtypes,('uint8',))
        with rasterio.open(self.root/'inputs/expected_candidate.tif') as dataset:
            self.assertTrue(np.array_equal(actual,dataset.read(1)))
        self.assertFalse(result['diagnostics']['permanent_conversion_confirmed'])
        self.assertFalse(result['diagnostics']['threshold_calibration_verified'])
        self.assertEqual(result['provenance']['source']['kind'],'synthetic_fixture')

    def test_separate_runs_and_inputs_unchanged(self):
        before=sha256(self.manifest)
        first,second=self.run_analysis(),self.run_analysis()
        self.assertNotEqual(first['run_id'],second['run_id'])
        self.assertEqual(before,sha256(self.manifest))

    def test_policy_hash_mismatch_refused_before_writing(self):
        manifest=self.read_manifest();manifest['policy_sha256']='0'*64;self.write_manifest(manifest)
        with self.assertRaisesRegex(ValueError,'policy_sha256'):
            self.run_analysis()
        self.assertFalse((self.root/'out').exists())

    def test_season_mismatch_refused(self):
        manifest=self.read_manifest();manifest['windows']['after']['start']='2023-05-01';self.write_manifest(manifest)
        with self.assertRaisesRegex(ValueError,'calendar-season'):
            self.run_analysis()

    def test_after_dates_cannot_enter_before_window(self):
        manifest=self.read_manifest();manifest['observations'][0]['date']='2023-06-01';self.write_manifest(manifest)
        with self.assertRaisesRegex(ValueError,'declared window'):
            self.run_analysis()

    def test_reused_probability_is_not_independent_observation(self):
        manifest=self.read_manifest();manifest['observations'][1]['probabilities']=manifest['observations'][0]['probabilities'];self.write_manifest(manifest)
        with self.assertRaisesRegex(ValueError,'reused'):
            self.run_analysis()

    def test_probability_not_normalized_refused(self):
        path=self.read_manifest()['observations'][0]['probabilities']
        with rasterio.open(path,'r+') as dataset:
            values=dataset.read();values[:,15,15]=.8;dataset.write(values)
        with self.assertRaisesRegex(ValueError,'sum to one'):
            self.run_analysis()

    def test_nan_without_nodata_or_quality_mask_refused(self):
        path=self.read_manifest()['observations'][0]['probabilities']
        with rasterio.open(path,'r+') as dataset:
            values=dataset.read();values[:,15,15]=np.nan;dataset.write(values)
        with self.assertRaisesRegex(ValueError,'finite'):
            self.run_analysis()

    def test_geographic_degree_grid_refused_as_not_metre_pixels(self):
        path=self.read_manifest()['observations'][0]['probabilities']
        with rasterio.open(path,'r+') as dataset:dataset.crs='EPSG:4326'
        with self.assertRaisesRegex(ValueError,'projected CRS'):
            self.run_analysis()

    def test_same_shape_shifted_transform_refused(self):
        path=self.read_manifest()['observations'][1]['probabilities']
        with rasterio.open(path,'r+') as dataset:dataset.transform=from_origin(500010,3000000,10,10)
        with self.assertRaisesRegex(ValueError,'grids differ'):
            self.run_analysis()

    def test_probabilities_cannot_be_rgb_or_class_label_map(self):
        manifest=self.read_manifest();manifest['probability_band_order']=['red','green','blue'];self.write_manifest(manifest)
        with self.assertRaisesRegex(ValueError,'nine official'):
            self.run_analysis()

    def test_long_observation_gap_is_not_persistence_evidence(self):
        manifest=self.read_manifest();manifest['observations'][1]['date']='2022-06-02';self.write_manifest(manifest)
        result=self.run_analysis()
        self.assertEqual(result['diagnostics']['valid_pixels'],0)
        self.assertEqual(result['diagnostics']['candidate_pixels'],0)

    def test_after_values_do_not_leak_into_before_landcover(self):
        first=self.run_analysis()
        with rasterio.open(self.artifact(first,'landcover_before')['path']) as dataset:before=dataset.read(1)
        for item in self.read_manifest()['observations']:
            if item['period']=='after':
                with rasterio.open(item['probabilities'],'r+') as dataset:
                    values=np.full((9,16,16),.05/8,np.float32);values[6]=.95;dataset.write(values)
        second=self.run_analysis()
        with rasterio.open(self.artifact(second,'landcover_before')['path']) as dataset:after=dataset.read(1)
        self.assertTrue(np.array_equal(before,after))


if __name__=='__main__':unittest.main()
