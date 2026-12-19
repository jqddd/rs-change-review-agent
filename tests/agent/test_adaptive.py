"""Offline orchestration regressions. No API calls, no detector weights."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from agent_framework.adaptive import (run_adaptive,sha,SELECT,INIT,UPDATE,POINT,AUTO,
                                      M3C2,shortlist,steps,Stop)
from agent_framework.tool_selection import manifest_checks
from agent_framework.routing_evaluation import assess


def intent(task='T01',operation='detect',requirement='standard'):
    return dict(task=task,operation=operation,requirement=requirement)


class Fixture:
    def __init__(self,folder,*detectors):
        self.run_dir=folder
        self.tools={t:dict(input_schema={}) for t in (SELECT,*detectors)}
        self.calls=[]
        self.fail=set()
        self.bad=False
        self.uniform=False
        self.aligned=True

    def invoke(self,tool,args):
        self.calls.append((tool,args))
        if tool in self.fail:
            return dict(ok=False,error='detector failed')
        if tool==SELECT:
            rows=[dict(tool=t,status='precheck_passed',
                       remaining_checks=[] if self.aligned else ['Independent alignment evidence'])
                  for t in self.tools if t!=SELECT]
            evidence=[dict(path=args[k],sha256=sha(args[k])) for k in
                      ('image_before','image_after','analysis_manifest') if k in args]
            return dict(ok=True,result=dict(diagnostics=dict(task_id=args['task_id'],operation=args['operation'],
                        candidates=rows,input_evidence=evidence)))
        kinds={INIT:['monitor_state','monitor_arrays'],UPDATE:['monitor_state','monitor_arrays'],
               M3C2:['point_changes','native_parameters'],
               POINT:['mask_label','candidate_metadata','candidate_masks']}.get(tool,['mask_label'])
        files=[]
        verified=[]
        for kind in ['run_record']+([] if self.bad else kinds):
            path=self.run_dir/(tool+'-'+kind)
            path.write_text(kind,encoding='utf8')
            files.append(dict(kind=kind,path=str(path)))
            verified.append(dict(path=str(path),sha256=sha(path)))
        d=dict(mode='single_point',total_pixels=10,changed_pixels=0 if self.uniform else 1)
        return dict(ok=True,result=dict(artifacts=files,diagnostics=d),verified_artifacts=verified)


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        folder=Path(__file__).resolve().parents[2]/'work/mcp-temp'
        folder.mkdir(exist_ok=True,parents=True)
        temp=tempfile.TemporaryDirectory(dir=folder)
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.data=self.root/'private.json'
        self.data.write_text('{"path":"secret.tif"}',encoding='utf8')
        self.b=Fixture(self.root,'first','second')
        self.llm=Mock()
        self.llm.chat.side_effect=[json.dumps(intent()),'{"tool":"first"}']

    def execute(self,**options):
        return run_adaptive(self.b,self.llm,'request',manifest=self.data,**options)

    def test_fallback_and_privacy(self):
        self.b.fail={'first'}
        report=self.execute()
        self.assertEqual(report['status'],'completed')
        self.assertEqual(report['calls'],3)
        self.assertEqual(report['deliveries'][0]['tool'],'second')
        self.assertNotIn('private.json',str(self.llm.chat.call_args_list))
        self.assertNotIn('secret.tif',str(self.llm.chat.call_args_list))

    def test_no_fallback_outside_budget(self):
        self.b.fail={'first'}
        self.assertEqual(self.execute(max_calls=2)['status'],'budget_exhausted')
        self.assertEqual(len(self.b.calls),2)

    def test_all_failed(self):
        self.b.fail={'first','second'}
        self.assertEqual(self.execute()['status'],'failed')

    def test_record_without_output_never_completes(self):
        self.b.bad=True
        self.assertEqual(self.execute()['status'],'failed')

    def test_uniform_needs_review(self):
        self.b.uniform=True
        self.assertEqual(self.execute()['status'],'needs_review')

    def test_alignment_evidence(self):
        self.b.aligned=False
        self.assertEqual(self.execute()['status'],'needs_input')
        self.assertEqual(len(self.b.calls),1)

    def test_unregistered_choice(self):
        self.llm.chat.side_effect=[json.dumps(intent()),'{"tool":"outside"}']
        self.assertEqual(self.execute()['status'],'needs_review')
        self.assertEqual(len(self.b.calls),1)

    def test_point_prompt(self):
        self.b=Fixture(self.root,POINT,AUTO)
        self.assertEqual(self.execute(intent=intent('T18','point'))['deliveries'][0]['tool'],POINT)

    def test_significance(self):
        self.b=Fixture(self.root,'rs_c2c_compare_pointclouds',M3C2)
        r=self.execute(intent=intent('T17','detect','significance'))
        self.assertEqual(r['deliveries'][0]['tool'],M3C2)

    def test_unsupported(self):
        self.assertEqual(self.execute(intent=intent('T17','detect','unsupported'))['status'],'unsupported')
        self.assertFalse(self.b.calls)

    def test_missing_state(self):
        self.assertEqual(self.execute(intent=intent('T07','update'))['status'],'needs_input')
        self.assertFalse(self.b.calls)

    def test_versioned_state(self):
        self.b=Fixture(self.root,INIT,UPDATE)
        r=self.execute(intent=intent('T07','chain'),update=self.data)
        self.assertEqual(r['calls'],4)
        self.assertEqual(r['status'],'completed')
        self.assertEqual(self.b.calls[-1][1]['state_path'],r['deliveries'][0]['artifacts']['monitor_state'])

    def test_invalid_operation(self):
        with self.assertRaises(Stop):
            steps(intent('T10','point'))

    def test_null_point(self):
        _,missing,_=manifest_checks({'point':None},{'signature':{}},self.data,'point')
        self.assertIn('point.x',missing)

    def test_guard_legacy_refusal(self):
        result=assess(dict(id='missing_after',expected_tool=None),dict(status='completed',
                      response='成功检测出了23处变化。',events=[],invocations=[]))
        self.assertFalse(result['strict_passed'])
