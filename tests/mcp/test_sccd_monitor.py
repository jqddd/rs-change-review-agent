"""Official native S-CCD, safe state continuity and time-series identity checks."""
from copy import deepcopy
from datetime import date
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pyxccd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from algorithms.sccd_monitor.inference import BANDS, canonical_hash, load_series, load_state, process, sha256


class SccdMonitorTests(unittest.TestCase):
    def setUp(self):
        parent=ROOT/'work/mcp-temp';parent.mkdir(parents=True,exist_ok=True)
        temporary=tempfile.TemporaryDirectory(dir=parent);self.addCleanup(temporary.cleanup);self.root=Path(temporary.name)
        self.dates=date(2000,1,1).toordinal()+np.arange(320,dtype=np.int64)*16
        wave=np.sin(2*np.pi*np.arange(320)*16/365.25)
        self.values=(np.array([1300,1700,1500,4800,2600,2100])[None,:]+wave[:,None]*np.array([30,40,80,600,200,100])[None,:]).astype(np.int64)
        self.values+=np.random.default_rng(47).integers(-20,21,self.values.shape)
        self.qa=np.zeros(320,dtype=np.int64)
        policy={'profile_id':'test-provisional','calibrated':False,'minimum_clear_observations':24,'minimum_history_days':730,
                'p_cg':.99,'conse':6,'anomaly_pcg':.9,'predictability_pcg':.9,'state_intervaldays':30,'lam':20}
        policy_path=self.root/'policy.json';policy_path.write_text(json.dumps(policy),encoding='utf-8')
        identity={'pixel_id':'synthetic-point','sensor':'synthetic','processing_level':'synthetic_scaled_reflectance',
                  'bands':BANDS,'units':'reflectance_scaled_10000','spatial_reference':{'type':'unreferenced_point','source_id':'synthetic-seasonal-v1'}}
        self.template={'schema_version':'0.1','identity':identity,'policy_path':str(policy_path),'policy_sha256':sha256(policy_path)}
        self.initial=self.manifest('initial',self.dates[:260],self.values[:260],self.qa[:260])
        self.update=self.manifest('update',self.dates[260:],self.values[260:],self.qa[260:])

    def manifest(self,name,dates,values,qa,**changes):
        series=self.root/f'{name}.npz';np.savez(series,dates=dates,values=values,qa=qa)
        content=deepcopy(self.template);content.update(series_path=str(series),as_of=date.fromordinal(int(dates[-1])).isoformat());content.update(changes)
        path=self.root/f'{name}.json';path.write_text(json.dumps(content),encoding='utf-8');return path

    def initialize(self):
        result=process(str(self.initial),str(self.root/'out'))
        state=next(x['path'] for x in result['artifacts'] if x['kind']=='monitor_state')
        return result,state

    def test_official_initialization_roundtrip_and_update_match_native(self):
        result,state=self.initialize()
        native=pyxccd.sccd_detect(self.dates[:260],*[self.values[:260,i] for i in range(6)],self.qa[:260])
        loaded,metadata,_=load_state(state)
        self.assertEqual(loaded.nrt_mode,native.nrt_mode)
        self.assertTrue(np.array_equal(loaded.nrt_model,native.nrt_model))
        expected=pyxccd.sccd_update(native,self.dates[260:],*[self.values[260:,i] for i in range(6)],self.qa[260:])
        updated=process(str(self.update),str(self.root/'out'),state)
        actual,_,_=load_state(next(x['path'] for x in updated['artifacts'] if x['kind']=='monitor_state'))
        self.assertTrue(np.array_equal(actual.nrt_model,expected.nrt_model))
        self.assertEqual(updated['diagnostics']['completed_spectral_breaks'],[])
        self.assertEqual(metadata['last_observation_ordinal'],int(self.dates[259]))
        self.assertTrue(result['diagnostics']['monitoring_ready'])

    def test_persistent_synthetic_change_differs_from_normal_season(self):
        _,state=self.initialize()
        changed=self.values[260:]+np.array([1000,1000,1000,-2400,1500,1500])
        manifest=self.manifest('change',self.dates[260:],changed,self.qa[260:])
        result=process(str(manifest),str(self.root/'out'),state)
        self.assertGreaterEqual(len(result['diagnostics']['completed_spectral_breaks']),1)
        self.assertFalse(result['diagnostics']['cause_identified'])

    def test_unsorted_and_duplicate_dates_are_rejected(self):
        for name,dates in [('unsorted',self.dates[:260][::-1]),('duplicate',np.repeat(self.dates[0],260))]:
            manifest=self.manifest(name,dates,self.values[:260],self.qa[:260])
            with self.assertRaisesRegex(ValueError,'strictly increasing'):
                load_series(str(manifest))

    def test_float_reflectance_is_not_silently_rescaled(self):
        manifest=self.manifest('float',self.dates[:260],self.values[:260]/10000.,self.qa[:260])
        with self.assertRaisesRegex(ValueError,'integer'):
            load_series(str(manifest))

    def test_future_data_relative_to_as_of_rejected(self):
        manifest=self.manifest('future',self.dates[:260],self.values[:260],self.qa[:260],as_of='2000-01-01')
        with self.assertRaisesRegex(ValueError,'future leakage'):
            load_series(str(manifest))

    def test_insufficient_or_cloud_obscured_history_is_rejected(self):
        for name,dates,values,qa in [('few',self.dates[:10],self.values[:10],self.qa[:10]),
                                    ('cloud',self.dates[:260],self.values[:260],np.full(260,4))]:
            manifest=self.manifest(name,dates,values,qa)
            with self.assertRaisesRegex(ValueError,'Insufficient'):
                process(str(manifest),str(self.root/'out'))
        self.assertFalse((self.root/'out').exists())

    def test_state_identity_and_replayed_history_rejected(self):
        _,state=self.initialize()
        changed=json.loads(self.update.read_text());changed['identity']['pixel_id']='wrong-field';path=self.root/'wrong.json';path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError,'identity differs'):
            process(str(path),str(self.root/'out'),state)
        with self.assertRaisesRegex(ValueError,'strictly later'):
            process(str(self.initial),str(self.root/'out'),state)

    def test_policy_updates_cannot_change_frozen_settings(self):
        _,state=self.initialize();changed=json.loads(self.update.read_text());policy_path=self.root/'changed_policy.json'
        policy=json.loads(Path(changed['policy_path']).read_text());policy['p_cg']=.95;policy_path.write_text(json.dumps(policy))
        changed.update(policy_path=str(policy_path),policy_sha256=sha256(policy_path));path=self.root/'changed_manifest.json';path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError,'frozen initialization policy'):
            process(str(path),str(self.root/'out'),state)

    def test_corrupt_state_rejected_before_native_update(self):
        _,state=self.initialize();metadata=json.loads(Path(state).read_text());Path(metadata['arrays_path']).write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError,'SHA256'):
            load_state(state)

    def test_object_arrays_are_rejected_without_pickle(self):
        path=self.root/'object.npz';np.savez(path,dates=np.array([object()],dtype=object),values=self.values[:1],qa=self.qa[:1])
        manifest=deepcopy(self.template);manifest.update(series_path=str(path),as_of='2026-01-01');p=self.root/'object.json';p.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            load_series(str(p))


if __name__=='__main__':
    unittest.main()
