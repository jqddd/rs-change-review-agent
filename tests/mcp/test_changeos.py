"""T11 validity/voting/output contracts; fake backend tests are not model evidence."""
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
from algorithms.changeos.backend import object_vote
from algorithms.changeos.inference import prepare_inputs,run_manifest
from scripts.make_changeos_fixture import create_fixture

class FakeBackend:
    def predict(self,*_):
        loc=np.zeros((1024,1024),bool);loc[50:60,50:60]=True
        damage=np.zeros(loc.shape,np.uint8);damage[50:60,50:60]=3
        return {'building':loc,'pixel_damage':damage}
    def provenance(self):return {'algorithm':'explicit_contract_mock','device':'cpu','real_model_executed':False}

class ChangeOSContractTests(unittest.TestCase):
    def setUp(self):
        base=ROOT/'work/mcp-temp';base.mkdir(parents=True,exist_ok=True)
        temp=tempfile.TemporaryDirectory(dir=base);self.addCleanup(temp.cleanup)
        self.root=Path(temp.name);self.manifest=create_fixture(self.root/'fixture');self.output=self.root/'out'
    def edit(self,callback):
        value=json.loads(self.manifest.read_text());callback(value);self.manifest.write_text(json.dumps(value))
    def prepare(self):return prepare_inputs(str(self.manifest))
    def test_uint8_values_order_and_joint_validity(self):
        value=self.prepare();self.assertEqual(value['before'].shape,(3,1024,1024))
        self.assertEqual(value['before'].dtype,np.uint8);self.assertEqual(int((~value['valid']).sum()),128)
        self.assertTrue((value['before'][:,~value['valid']]==0).all())
    def test_relative_top_manifest_rejected(self):
        with self.assertRaises(ValueError):prepare_inputs('manifest.json')
    def test_missing_quality_rejected(self):
        self.edit(lambda m:m['before'].pop('valid_mask'))
        with self.assertRaises(ValueError):self.prepare()
    def test_wrong_band_order_rejected(self):
        self.edit(lambda m:m['after'].update(band_order=['B','G','R']))
        with self.assertRaises(ValueError):self.prepare()
    def test_wrong_pixel_units_rejected(self):
        self.edit(lambda m:m['after'].update(unit='reflectance_0_1'))
        with self.assertRaises(ValueError):self.prepare()
    def test_wrong_event_date_rejected(self):
        self.edit(lambda m:m.update(event_date='2023-01-01'))
        with self.assertRaises(ValueError):self.prepare()
    def test_grid_mismatch_rejected_before_output(self):
        with rasterio.open(self.manifest.parent/'after.tif','r+') as ds:ds.transform=from_origin(500001,3200000,.5,.5)
        with self.assertRaisesRegex(ValueError,'grids differ'):self.prepare()
        self.assertFalse(self.output.exists())
    def test_wrong_dtype_rejected(self):
        path=self.manifest.parent/'after.tif'
        with rasterio.open(path) as ds:profile=ds.profile;data=ds.read()
        profile.update(dtype='float32')
        with rasterio.open(path,'w',**profile) as ds:ds.write(data.astype(np.float32))
        with self.assertRaisesRegex(ValueError,'uint8'):self.prepare()
    def test_mislabelled_band_metadata_rejected(self):
        with rasterio.open(self.manifest.parent/'after.tif','r+') as ds:ds.set_band_description(1,'B')
        with self.assertRaisesRegex(ValueError,'metadata'):self.prepare()
    def test_invalid_quality_labels_rejected(self):
        with rasterio.open(self.manifest.parent/'after_valid.tif','r+') as ds:
            data=ds.read(1);data[100,100]=2;ds.write(data,1)
        with self.assertRaisesRegex(ValueError,'0/1'):self.prepare()
    def test_all_invalid_rejected(self):
        with rasterio.open(self.manifest.parent/'after_valid.tif','r+') as ds:ds.write(np.zeros((1024,1024),np.uint8),1)
        with self.assertRaisesRegex(ValueError,'No valid'):self.prepare()
    def test_nodata_participates_in_validity(self):
        with rasterio.open(self.manifest.parent/'before.tif','r+') as ds:
            data=ds.read();data[:,100,100]=0;ds.write(data);ds.nodata=0
        value=self.prepare();self.assertFalse(value['valid'][100,100])
    def test_policy_cannot_change_author_weighting(self):
        path=self.manifest.parent/'policy.json';value=json.loads(path.read_text());value['damage_class_weights']=[1,1,1,1];path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError,'policy'):self.prepare()
    def test_weighted_vote_differs_from_plain_majority(self):
        loc=np.ones((2,2),bool);damage=np.array([[1,1],[1,2]])
        np.testing.assert_array_equal(object_vote(loc,damage),2) # 3*8 < 1*38
    def test_eight_connected_diagonal_votes_as_one_object(self):
        loc=np.eye(2,dtype=bool);damage=np.array([[1,0],[0,2]])
        output=object_vote(loc,damage);self.assertEqual(output[0,0],2);self.assertEqual(output[1,1],2)
        self.assertEqual(output[0,1],0)
    def test_all_background_damage_in_building_falls_back_to_class1(self):
        np.testing.assert_array_equal(object_vote(np.ones((2,2),bool),np.zeros((2,2),np.uint8)),1)
    def test_no_building_returns_all_background(self):
        np.testing.assert_array_equal(object_vote(np.zeros((2,2),bool),np.ones((2,2),np.uint8)),0)
    def test_equal_weight_score_uses_first_damage_class(self):
        loc=np.ones((1,49),bool);damage=np.array([[2]*11+[4]*38]) #11*38 ==38*11
        np.testing.assert_array_equal(object_vote(loc,damage),2)
    def test_vote_invalid_label_rejected(self):
        with self.assertRaises(ValueError):object_vote(np.ones((2,2)),np.full((2,2),255))
    def test_mock_outputs_preserve_grid_nodata_unique_runs(self):
        with patch('algorithms.changeos.inference.backend.get_backend',return_value=FakeBackend()):
            first=run_manifest(str(self.manifest),str(self.output));second=run_manifest(str(self.manifest),str(self.output))
        self.assertNotEqual(first['run_id'],second['run_id']);self.assertEqual(first['diagnostics']['building_pixels'],100)
        self.assertEqual(first['diagnostics']['damage_pixels']['major_damage'],100)
        paths={a['kind']:a['path'] for a in first['artifacts']}
        with rasterio.open(paths['damage_class']) as ds:
            self.assertEqual(ds.crs.to_string(),'EPSG:32650');self.assertEqual(ds.nodata,255)
            data=ds.read(1);self.assertEqual(set(np.unique(data)),{0,3,255})
        with rasterio.open(paths['valid_mask']) as ds:self.assertIsNone(ds.nodata)
    def test_invalid_is_removed_before_voting(self):
        fake=FakeBackend()
        def prediction(*_):
            loc=np.zeros((1024,1024),bool);loc[0,:10]=True
            damage=np.zeros(loc.shape,np.uint8);damage[0,:8]=2;damage[0,8:10]=4
            return {'building':loc,'pixel_damage':damage}
        fake.predict=prediction
        with patch('algorithms.changeos.inference.backend.get_backend',return_value=fake):result=run_manifest(str(self.manifest),str(self.output))
        self.assertEqual(result['diagnostics']['damage_pixels']['destroyed'],2)
        self.assertEqual(result['diagnostics']['damage_pixels']['minor_damage'],0)
    def test_validation_precedes_model_loading(self):
        self.edit(lambda m:m['before'].pop('valid_mask'))
        with patch('algorithms.changeos.inference.backend.get_backend') as factory:
            with self.assertRaises(ValueError):run_manifest(str(self.manifest),str(self.output))
        factory.assert_not_called();self.assertFalse(self.output.exists())

if __name__=='__main__':unittest.main()
