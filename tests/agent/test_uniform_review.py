import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from agent_framework.adaptive import sha, SELECT
from agent_framework.uniform_review import COMPARE, PEERS, run_reviewed, review_uniform


class UniformReviewTests(unittest.TestCase):
    def setUp(self):
        folder=Path(__file__).resolve().parents[2]/'work/mcp-temp'
        folder.mkdir(exist_ok=True,parents=True)
        directory=tempfile.TemporaryDirectory(dir=folder)
        self.addCleanup(directory.cleanup)
        self.root=Path(directory.name).resolve()
        self.primary,self.peer=PEERS['T01']
        self.before=self.root/'before'
        self.after=self.root/'after'
        self.before.write_bytes(b'before')
        self.after.write_bytes(b'after')
        self.allowed=[self.primary,self.peer]
        self.bridge=Mock(run_dir=self.root,invocations=[],tools={
            t:{'input_schema':{}} for t in (SELECT,self.primary,self.peer,COMPARE)})
        self.bridge.invoke.side_effect=self.invoke
        self.llm=Mock()
        self.llm.chat.return_value=json.dumps(dict(tool=self.primary))
        self.initial=0
        self.difference=24
        self.fail=None
        self.corrupt=False

    def invoke(self,name,args):
        call=dict(tool=name,arguments=args,ok=name!=self.fail,result={},verified_artifacts=[])
        self.bridge.invocations.append(call)
        if not call['ok']:
            return call
        if name==SELECT:
            call['result']['diagnostics']=dict(task_id='T01',operation='detect',
                candidates=[dict(tool=t,status='precheck_passed') for t in self.allowed],
                input_evidence=[dict(path=str(p),sha256=sha(p)) for p in (self.before,self.after)])
            return call
        d=dict(total_pixels=65536,changed_pixels=self.initial if name==self.primary else 24)
        if name==COMPARE:
            d=dict(joint_valid_pixels=65536,disagreement_pixels=self.difference)
        files=[]
        for kind in ('run_record','disagreement' if name==COMPARE else 'mask_label'):
            path=self.root/(name+kind)
            path.write_bytes(b'record')
            files.append(dict(kind=kind,path=str(path)))
            call['verified_artifacts'].append(dict(path=str(path),sha256=sha(path)))
        if self.corrupt and name==COMPARE:
            path.write_bytes(b'changed')
        call.update(result=dict(artifacts=files,diagnostics=d))
        return call

    def execute(self,limit=6):
        return run_reviewed(self.bridge,self.llm,'test',max_calls=limit,
            before=self.before,after=self.after,
            intent=dict(task='T01',operation='detect',requirement='standard'))

    def test_review_preserves_primary(self):
        r=self.execute()
        self.assertEqual(r['status'],'needs_review')
        self.assertEqual(r['review']['state'],'disagreement')
        self.assertEqual(r['review']['disagreement_pixels'],24)
        self.assertEqual([d['tool'] for d in r['deliveries']],[self.primary])
        self.assertEqual([c['tool'] for c in self.bridge.invocations],[SELECT,self.primary,self.peer,COMPARE])
        review_uniform(self.bridge,r,self.bridge.invocations)
        self.assertEqual(len(self.bridge.invocations),4)

    def test_full_foreground(self):
        self.initial=65536
        self.difference=65536-24
        self.assertEqual(self.execute()['review']['peer_pixels'],24)

    def test_non_uniform_no_cost(self):
        self.initial=23
        result=self.execute()
        self.assertNotIn('review',result)
        self.assertEqual(result['calls'],2)

    def test_reserves_both_calls(self):
        self.assertEqual(self.execute(3)['review']['reason'],'reserve_two_calls')
        self.assertEqual(len(self.bridge.invocations),2)

    def test_rejects_unlisted_peer(self):
        self.allowed=[self.primary]
        self.assertEqual(self.execute()['review']['reason'],'no_eligible_peer')
        self.assertEqual(len(self.bridge.invocations),2)

    def test_bad_disagreement_hash(self):
        self.corrupt=True
        self.assertEqual(self.execute()['review']['reason'],'invalid_disagreement_artifact')

    def test_failed_peer_keeps_original(self):
        self.fail=self.peer
        result=self.execute()
        self.assertEqual(result['review']['state'],'failed')
        self.assertEqual(result['calls'],3)
        self.assertEqual(result['status'],'needs_review')

    def test_no_comparison_tool(self):
        del self.bridge.tools[COMPARE]
        self.assertEqual(self.execute()['review']['reason'],'comparison_unavailable')
        self.assertEqual(len(self.bridge.invocations),2)

    def test_changed_source(self):
        def replace(name,args):
            call=self.invoke(name,args)
            if name==self.primary:
                self.before.write_bytes(b'different')
            return call
        self.bridge.invoke.side_effect=replace
        self.assertEqual(self.execute()['review']['reason'],'source_mismatch')
        self.assertEqual(len(self.bridge.invocations),2)
