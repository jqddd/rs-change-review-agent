"""COLD native controlled checks and input/time/provenance contracts."""
from datetime import date
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pyxccd
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from algorithms.cold_monitor.inference import load_series,native_detect,run_manifest,trajectory_rows
from scripts.make_cold_fixture import create_fixture


class COLDContracts(unittest.TestCase):
    def setUp(self):
        base=ROOT/'work/mcp-temp';base.mkdir(parents=True,exist_ok=True)
        temporary=tempfile.TemporaryDirectory(dir=base);self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name);self.manifest=create_fixture(self.root/'fixture');self.out=self.root/'out'
    def edit(self,callback):
        m=json.loads(self.manifest.read_text());callback(m);self.manifest.write_text(json.dumps(m),encoding='utf-8')
    def arrays(self,callback):
        path=self.manifest.parent/'series.npz'
        with np.load(path,allow_pickle=False) as archive:a={key:archive[key].copy() for key in archive.files}
        callback(a);np.savez_compressed(path,**a)
    def policy(self,callback):
        path=self.manifest.parent/'policy.json';p=json.loads(path.read_text());callback(p);path.write_text(json.dumps(p))
        self.edit(lambda m:m.update(policy_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    def prepare(self):return load_series(str(self.manifest))
    def analyze(self):return run_manifest(str(self.manifest),str(self.out))
    def test_native_sustained_step_has_expected_break_date(self):
        r=self.analyze();self.assertEqual(r['diagnostics']['confirmed_break_count'],1)
        detected=date.fromisoformat(r['diagnostics']['breakpoints'][0]['date'])
        self.assertLessEqual(abs((detected-date(2010,1,1)).days),16)
        self.assertFalse(r['diagnostics']['breakpoints'][0]['cause_identified'])
    def test_native_stable_seasonal_series_has_no_confirmed_break(self):
        self.manifest=create_fixture(self.root/'stable','stable')
        r=self.analyze();self.assertEqual(r['diagnostics']['confirmed_break_count'],0)
        self.assertEqual(r['diagnostics']['segment_count'],1)
    def test_native_two_sustained_steps_return_two_breaks_without_causal_claim(self):
        self.manifest=create_fixture(self.root/'recovery','recovery')
        r=self.analyze();self.assertEqual(r['diagnostics']['confirmed_break_count'],2)
        for b in r['diagnostics']['breakpoints']:
            self.assertFalse(b['cause_identified'])
            if b['empirical_spectral_rule']:self.assertFalse(b['empirical_spectral_rule']['is_semantic_ground_truth'])
    def test_wrapper_native_arrays_equal_direct_official_call(self):
        c=self.prepare();p=c['policy']
        expected=pyxccd.cold_detect_flex(c['dates'],c['values'],c['qa'],lam=p['lam'],p_cg=p['p_cg'],conse=p['conse'],pos=1,output_cm=False,gap_days=p['gap_days'],tmask_b1_index=2,tmask_b2_index=5)
        actual=native_detect(c);np.testing.assert_array_equal(actual,expected)
    def test_unique_outputs_safe_npz_and_inputs_unchanged(self):
        before={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.manifest.parent.iterdir() if p.is_file()}
        a=self.analyze();b=self.analyze();self.assertNotEqual(a['run_id'],b['run_id'])
        paths={item['kind']:Path(item['path']) for item in a['artifacts']}
        self.assertFalse(set(paths.values()) & {Path(item['path']) for item in b['artifacts']})
        with np.load(paths['native_segments'],allow_pickle=False) as archive:
            self.assertFalse(archive['segments'].dtype.hasobject);self.assertEqual(len(archive['segments']),2)
        self.assertEqual(json.loads(paths['run_record'].read_text())['run_id'],a['run_id'])
        self.assertTrue(paths['trajectory'].read_text().startswith('date,ordinal,segment_index,model_supported'))
        self.assertEqual(before,{p:hashlib.sha256(p.read_bytes()).hexdigest() for p in before})
    def test_trajectory_does_not_extrapolate_outside_native_support(self):
        c=self.prepare();native=native_detect(c)
        native['t_start']=int(c['dates'][20]);native['t_end']=int(c['dates'][40])
        rows=list(trajectory_rows(native,c))
        self.assertEqual(rows[0]['model_supported'],0);self.assertEqual(rows[0]['nir'],'')
        self.assertEqual(rows[-1]['model_supported'],0);self.assertEqual(rows[-1]['red'],'')
    def test_relative_top_manifest_rejected(self):
        with self.assertRaisesRegex(ValueError,'absolute'):load_series('analysis_manifest.json')
    def test_wrong_task_rejected(self):
        self.edit(lambda m:m.update(task='online_sccd'))
        with self.assertRaisesRegex(ValueError,'historical_cold'):self.prepare()
    def test_wrong_units_rejected(self):
        self.edit(lambda m:m['identity'].update(units='reflectance_0_1'))
        with self.assertRaisesRegex(ValueError,'scaled-reflectance'):self.prepare()
    def test_wrong_band_order_rejected(self):
        self.edit(lambda m:m['identity']['bands'].reverse())
        with self.assertRaisesRegex(ValueError,'six'):self.prepare()
    def test_future_observation_rejected(self):
        self.edit(lambda m:m.update(as_of='2010-01-01'))
        with self.assertRaisesRegex(ValueError,'Future'):self.prepare()
    def test_duplicate_dates_rejected_without_sort_or_median(self):
        self.arrays(lambda a:a['dates'].__setitem__(1,a['dates'][0]))
        with self.assertRaisesRegex(ValueError,'strictly increasing'):self.prepare()
    def test_out_of_order_dates_rejected(self):
        self.arrays(lambda a:a.update(dates=a['dates'][::-1]))
        with self.assertRaisesRegex(ValueError,'strictly increasing'):self.prepare()
    def test_float_reflectance_not_silently_scaled(self):
        self.arrays(lambda a:a.update(values=a['values'].astype(float)/10000))
        with self.assertRaisesRegex(ValueError,'integer'):self.prepare()
    def test_unmapped_sensor_qa_bits_rejected(self):
        self.arrays(lambda a:a['qa'].__setitem__(1,1024))
        with self.assertRaisesRegex(ValueError,'cfmask'):self.prepare()
    def test_clear_fill_not_treated_as_reflectance(self):
        self.arrays(lambda a:a['values'].__setitem__((1,0),-9999))
        with self.assertRaisesRegex(ValueError,'reflectance'):self.prepare()
    def test_insufficient_usable_history_rejected(self):
        self.arrays(lambda a:a['qa'].__setitem__(slice(None,-20),4))
        with self.assertRaisesRegex(ValueError,'Insufficient'):self.prepare()
    def test_empty_policy_name_rejected(self):
        self.policy(lambda p:p.update(profile_id='  '))
        with self.assertRaisesRegex(ValueError,'named experimental'):self.prepare()
    def test_modified_policy_hash_rejected(self):
        p=self.manifest.parent/'policy.json';p.write_text(p.read_text()+' ')
        with self.assertRaisesRegex(ValueError,'policy_sha256'):self.prepare()
    def test_policy_cannot_claim_real_event_calibration(self):
        self.policy(lambda p:p.update(calibration_status='validated'))
        with self.assertRaisesRegex(ValueError,'experimental'):self.prepare()
    def test_invalid_tmask_indices_rejected(self):
        self.policy(lambda p:p.update(tmask_b1_index=0))
        with self.assertRaisesRegex(ValueError,'TMask'):self.prepare()
    def test_object_npz_rejected_before_native_execution(self):
        path=self.manifest.parent/'series.npz';np.savez_compressed(path,dates=np.array([{}],object),values=np.array([{}],object),qa=np.array([{}],object))
        with self.assertRaises(ValueError):self.prepare()
    def test_invalid_data_does_not_load_or_call_native_algorithm(self):
        self.edit(lambda m:m['identity'].pop('sensor'))
        with patch('algorithms.cold_monitor.inference.native_detect') as call:
            with self.assertRaises(ValueError):self.analyze()
        call.assert_not_called();self.assertFalse(self.out.exists())


if __name__=='__main__':unittest.main()
