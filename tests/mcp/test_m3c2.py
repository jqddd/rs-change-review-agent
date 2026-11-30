"""T17 contracts; native algorithm tests are recorded separately, not replaced here."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from algorithms.m3c2.inference import prepare_inputs,run_manifest,write_parameters,parse_native
from scripts.make_m3c2_fixture import create_fixture


class M3C2Contracts(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(dir=ROOT/'work/mcp-temp');self.addCleanup(temp.cleanup)
        self.directory=Path(temp.name);self.manifest=create_fixture(self.directory/'fixture');self.out=self.directory/'out'
    def edit(self,callback):
        m=json.loads(self.manifest.read_text());callback(m);self.manifest.write_text(json.dumps(m),encoding='utf-8')
    def policy(self,callback):
        path=self.manifest.parent/'policy.json';p=json.loads(path.read_text());callback(p);path.write_text(json.dumps(p),encoding='utf-8')
    def prepare(self):return prepare_inputs(str(self.manifest))
    def test_shapes_explicit_coordinates_and_local_shift(self):
        d=self.prepare();self.assertEqual(d['before'].shape,(1681,3));self.assertLess(len(d['after']),1681)
        self.assertLess(np.max(np.abs(d['local']['before'])),4)
        np.testing.assert_allclose(d['local']['before']+d['origin'],d['before'],rtol=0,atol=0)
    def test_relative_top_path_rejected(self):
        with self.assertRaises(ValueError):prepare_inputs('analysis_manifest.json')
    def test_missing_cloud_rejected(self):
        self.edit(lambda m:m['after'].update(path='missing.csv'))
        with self.assertRaises(ValueError):self.prepare()
    def test_date_order_rejected(self):
        self.edit(lambda m:m['after'].update(date='2020-01-01'))
        with self.assertRaisesRegex(ValueError,'precede'):self.prepare()
    def test_wrong_units_rejected(self):
        self.edit(lambda m:m['after']['coordinate_system'].update(unit='millimetre'))
        with self.assertRaisesRegex(ValueError,'metre'):self.prepare()
    def test_mismatched_frames_rejected(self):
        self.edit(lambda m:m['after']['coordinate_system'].update(id='EPSG:32649'))
        with self.assertRaisesRegex(ValueError,'same coordinate'):self.prepare()
    def test_vertical_reference_required(self):
        self.edit(lambda m:m['before']['coordinate_system'].pop('vertical_reference'))
        with self.assertRaisesRegex(ValueError,'vertical'):self.prepare()
    def test_unregistered_clouds_rejected(self):
        self.edit(lambda m:m['registration'].update(aligned=False))
        with self.assertRaisesRegex(ValueError,'aligned'):self.prepare()
    def test_registration_uncertainty_source_required(self):
        self.edit(lambda m:m['registration'].pop('error_source'))
        with self.assertRaisesRegex(ValueError,'error_source'):self.prepare()
    def test_negative_registration_error_rejected(self):
        self.edit(lambda m:m['registration'].update(error_m=-.1))
        with self.assertRaisesRegex(ValueError,'Registration error'):self.prepare()
    def test_nonfinite_coordinates_rejected(self):
        path=self.manifest.parent/'after.csv';a=np.loadtxt(path,delimiter=',',skiprows=1);a[0,0]=np.nan
        np.savetxt(path,a,delimiter=',',header='x,y,z',comments='')
        with self.assertRaisesRegex(ValueError,'finite'):self.prepare()
    def test_duplicate_coordinates_rejected(self):
        path=self.manifest.parent/'after.csv';a=np.loadtxt(path,delimiter=',',skiprows=1);a[1]=a[0]
        np.savetxt(path,a,delimiter=',',header='x,y,z',comments='')
        with self.assertRaisesRegex(ValueError,'Duplicate'):self.prepare()
    def test_extra_column_rejected(self):
        path=self.manifest.parent/'after.csv';path.write_text('x,y,z,label\n1,2,3,4\n')
        with self.assertRaisesRegex(ValueError,'header'):self.prepare()
    def test_bad_normal_mode_rejected(self):
        self.policy(lambda p:p.update(normal_mode='random'))
        with self.assertRaisesRegex(ValueError,'normal_mode'):self.prepare()
    def test_bad_scale_rejected(self):
        self.policy(lambda p:p.update(projection_diameter_m=0))
        with self.assertRaises(ValueError):self.prepare()
    def test_insufficient_neighbors_rejected(self):
        self.policy(lambda p:p.update(min_points=1))
        with self.assertRaisesRegex(ValueError,'min_points'):self.prepare()
    def test_empty_policy_name_rejected(self):
        self.policy(lambda p:p.update(profile_id='  '))
        with self.assertRaisesRegex(ValueError,'Named experimental'):self.prepare()
    def test_native_parameters_preserve_core_points_and_uncertainty(self):
        p=self.directory/'parameters.ini';write_parameters(self.prepare(),p);t=p.read_text()
        for part in ['M3C2VER=1','NormalMode=3','ProjDestIndex=2','SubsampleEnabled=false','RegistrationError=0.01','ExportDensityAtProjScale=true']:self.assertIn(part,t)
    def make_native(self,distance=None):
        p=self.directory/'native.asc';d=self.prepare();n=len(d['before'])
        vals=np.column_stack([d['local']['before'],np.full(n,.3),np.full(n,.02),np.ones(n),np.full(n,20),np.full(n,20)])
        if distance is not None:vals[:,3]=distance
        np.savetxt(p,vals,delimiter=',',header='//X,Y,Z,M3C2_distance,distance_uncertainty,significant_change,Npoints_cloud1,Npoints_cloud2',comments='')
        return p,d
    def test_nan_correspondence_is_invalid_even_if_native_significance_zero(self):
        p,d=self.make_native(np.nan);values=np.loadtxt(p,delimiter=',',skiprows=1);values[:,5]=0
        np.savetxt(p,values,delimiter=',',header='//X,Y,Z,M3C2_distance,distance_uncertainty,significant_change,Npoints_cloud1,Npoints_cloud2',comments='')
        _,valid,labels,_=parse_native(p,d);self.assertFalse(valid.any());self.assertTrue((labels==255).all())
    def test_native_point_order_cannot_be_silently_remapped(self):
        p,d=self.make_native();values=np.loadtxt(p,delimiter=',',skiprows=1);values=values[::-1]
        np.savetxt(p,values,delimiter=',',header='//X,Y,Z,M3C2_distance,distance_uncertainty,significant_change,Npoints_cloud1,Npoints_cloud2',comments='')
        with self.assertRaisesRegex(RuntimeError,'reordered'):parse_native(p,d)
    def test_missing_runtime_never_fakes_success(self):
        with patch('algorithms.m3c2.inference.runtime_status',return_value={'historically_verified_binary':False}):
            with self.assertRaisesRegex(ValueError,'no random/surrogate'):run_manifest(str(self.manifest),str(self.out))
        self.assertFalse(self.out.exists())


if __name__=='__main__':unittest.main()
