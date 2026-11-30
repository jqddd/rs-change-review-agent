"""Input contracts only; actual MATLAB/MEX execution has separate native evidence."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import rasterio
from rasterio.transform import from_origin
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from algorithms.irg_mcs.inference import prepare_inputs,run_manifest,_quote
from scripts.make_irg_mcs_fixture import create_fixture

class IRGContractTests(unittest.TestCase):
    def setUp(self):
        base=ROOT/'work/mcp-temp';base.mkdir(parents=True,exist_ok=True)
        temporary=tempfile.TemporaryDirectory(dir=base);self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name);self.manifest=create_fixture(self.root/'fixture')
        self.out=self.root/'out'
    def edit(self,callback):
        data=json.loads(self.manifest.read_text());callback(data);self.manifest.write_text(json.dumps(data))
    def prepare(self):return prepare_inputs(str(self.manifest))
    def test_prepared_modalities_shapes_and_policy(self):
        data=self.prepare();self.assertEqual(data['before'].shape,(128,128,3));self.assertEqual(data['after'].shape,(128,128,1))
        self.assertEqual(data['types'],['optical','sar']);self.assertEqual(data['policy']['superpixels'],400)
    def test_relative_manifest_rejected(self):
        with self.assertRaises(ValueError):prepare_inputs('analysis_manifest.json')
    def test_missing_input_rejected(self):
        self.edit(lambda m:m['before']['bands'][0].update(path='missing.tif'))
        with self.assertRaises(ValueError):self.prepare()
    def test_missing_sensor_rejected(self):
        self.edit(lambda m:m['before'].pop('sensor'))
        with self.assertRaises(ValueError):self.prepare()
    def test_unknown_modality_rejected(self):
        self.edit(lambda m:m['after'].update(modality='thermal'))
        with self.assertRaises(ValueError):self.prepare()
    def test_sar_db_unit_rejected(self):
        self.edit(lambda m:m['after']['bands'][0].update(unit='sigma0_db'))
        with self.assertRaises(ValueError):self.prepare()
    def test_nonpositive_sar_rejected(self):
        with rasterio.open(self.manifest.parent/'after.tif','r+') as d:
            values=d.read(1);values[0,0]=0;d.write(values,1)
        with self.assertRaisesRegex(ValueError,'positive'):self.prepare()
    def test_explicit_scale_offset(self):
        original=self.prepare()['before']
        with rasterio.open(self.manifest.parent/'before.tif','r+') as d:d.write((d.read()-.1)*10000)
        self.edit(lambda m:[b.update(scale=.0001,offset=.1) for b in m['before']['bands']])
        np.testing.assert_allclose(self.prepare()['before'],original,rtol=0,atol=1e-7)
    def test_missing_scale_rejected(self):
        self.edit(lambda m:m['before']['bands'][0].pop('scale'))
        with self.assertRaises(ValueError):self.prepare()
    def test_nodata_rejected_instead_of_filled(self):
        with rasterio.open(self.manifest.parent/'before.tif','r+') as d:
            values=d.read(1);values[0,0]=-9999;d.write(values,1)
        with self.assertRaisesRegex(ValueError,'NoData'):self.prepare()
    def test_cloud_quality_zero_rejected(self):
        with rasterio.open(self.manifest.parent/'after_valid.tif','r+') as d:
            values=d.read(1);values[0,0]=0;d.write(values,1)
        with self.assertRaisesRegex(ValueError,'fully valid'):self.prepare()
    def test_missing_quality_rejected(self):
        self.edit(lambda m:m['after'].pop('valid_mask'))
        with self.assertRaises(ValueError):self.prepare()
    def test_shifted_grid_rejected(self):
        with rasterio.open(self.manifest.parent/'after.tif','r+') as d:d.transform=from_origin(500010,3200000,10,10)
        with self.assertRaisesRegex(ValueError,'grids differ'):self.prepare()
    def test_reversed_dates_rejected(self):
        self.edit(lambda m:m['after'].update(date='2023-01-01'))
        with self.assertRaisesRegex(ValueError,'precede'):self.prepare()
    def test_constant_image_rejected(self):
        with rasterio.open(self.manifest.parent/'before.tif','r+') as d:d.write(np.ones((3,128,128),np.float32))
        with self.assertRaisesRegex(ValueError,'Constant'):self.prepare()
    def test_policy_calibration_claim_rejected(self):
        path=self.manifest.parent/'policy.json';m=json.loads(path.read_text());m['calibration_status']='validated';path.write_text(json.dumps(m))
        with self.assertRaises(ValueError):self.prepare()
    def test_too_small_graph_rejected(self):
        path=self.manifest.parent/'policy.json';m=json.loads(path.read_text());m['superpixels']=64;path.write_text(json.dumps(m))
        with self.assertRaises(ValueError):self.prepare()
    def test_empty_policy_name_rejected(self):
        path=self.manifest.parent/'policy.json';m=json.loads(path.read_text());m['profile_id']='  ';path.write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,'named experimental'):self.prepare()
    def test_missing_runtime_does_not_fake_prediction(self):
        with patch('algorithms.irg_mcs.inference.runtime_status',return_value={'available':False,'missing':['MATLAB executable']}):
            with self.assertRaisesRegex(ValueError,'runtime missing'):run_manifest(str(self.manifest),str(self.out))
        self.assertFalse(self.out.exists())
    def test_input_validation_precedes_matlab(self):
        self.edit(lambda m:m.pop('before'))
        with patch('algorithms.irg_mcs.inference.execute_matlab') as call:
            with self.assertRaises(ValueError):run_manifest(str(self.manifest),str(self.out))
        call.assert_not_called()
    def test_matlab_quotes_escape_single_quote_paths(self):
        self.assertEqual(_quote("D:/project's/file.mat"),"'D:/project''s/file.mat'")

if __name__=='__main__':unittest.main()
