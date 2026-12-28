"""Unit tests with small literal placeholders. No MCP, paid endpoint or image inference is started."""
from pathlib import Path
import sys,unittest,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
use_imports()
from register import message,profile
from adapter import Local,BIFA,CF,GUIDE
def goal(q='示例',fields=None):
    return [dict(role='system',content='contract'),dict(role='user',content=json.dumps(dict(question=q,inputs=fields or {'provided':['image_before','image_after']})))]
def choice(**opts):
    body=dict(task='T03',requirement='standard',priority='balanced',previous_failed=False,features={},candidates={BIFA:{},CF:{}})
    body.update(opts)
    return [dict(role='system',content='select'),dict(role='user',content=json.dumps(body))]
class Adapter(unittest.TestCase):
    def setUp(self):
        self.first={key(goal()):dict(effective=digest('contract'+GUIDE),reply='{}',response=digest('{}'))}
        self.his={BIFA:.1,CF:.2}
        self.a=Local(self.first,self.his)
    def test_repeat(self):
        self.a.chat(goal());self.a.chat(goal())
        self.assertEqual([v['method'] for v in self.a.calls],['first','repeat'])
        self.assertEqual(self.a.shared.native,1)
        self.assertEqual(self.a.shared.reused,1)
    def test_distinct(self):
        self.a.chat(goal())
        for msg in (goal('新示例'),goal(fields={'provided':['analysis_manifest']}),[dict(role='system',content='new'),goal()[1]]):
            with self.assertRaises(KeyError):self.a.chat(msg)
    def test_corrupt(self):
        self.first[key(goal())]['reply']='X'
        with self.assertRaises(ValueError):self.a.chat(goal())
    def test_history(self):
        self.assertEqual(json.loads(self.a.chat(choice()))['tool'],CF)
        self.assertEqual(self.a.shared.native,0)
        self.assertEqual(self.a.shared.reused,0)
    def test_outside(self):
        for args in [dict(previous_failed=True),dict(task='T01'),dict(requirement='other'),dict(priority='speed'),dict(candidates={CF:{},'test':{}})]:
            self.assertFalse(json.loads(self.a.chat(choice(**args)))['tool'])
        self.assertTrue(all(v['method']=='defer' for v in self.a.calls))
    @unittest.skipUnless((D/'protocol/dsfresh.job.json').is_file(), 'requires separate workbench archive')
    def test_inputs(self):
        a,b=map(profile,JOBS)
        self.assertEqual((len(a),len(b),len(set(a)),len(set(b))),(966,1087,50,41))
        self.assertFalse(set(a)&set(b))
    @unittest.skipUnless((D/'protocol/dsfresh.job.json').is_file(), 'requires separate workbench archive')
    def test_unmodified_order(self):
        for job in JOBS:
            tag,n=JOBS[job]
            cfg,cat=order(job)
            self.assertEqual(len(cat),n)
            self.assertEqual(len(set(cfg['order'])),n)
    def test_job_scope(self):
        self.assertEqual(set(JOBS),{'reuse-fresh','reuse-mixed'})
    @unittest.skipUnless((D/'deepseek/dsfresh.json').is_file(), 'requires separate workbench archive')
    def test_reference_links(self):
        root=D/'panels'/read(D/'deepseek/dsfresh.json')['batch']
        parent=read(root/'closed.json')
        actual=read(ensure(root/'live.json',parent['live_sha256']))
        cfg,cat=order('reuse-fresh')
        self.assertEqual(actual['order'],cfg['order'])
        for k in (actual['order'][0],actual['order'][-1]):
            base=read(ensure(root/'decisions'/(k+'.json'),actual['receipts'][k]))
            prior=read(ensure(root/'records'/(k+'.json'),parent['receipts'][k]))
            self.assertEqual(base,prior['live'])
            prompt=read(ensure(root/'live'/k/'planner.json',base['files']['planner.json']))[0]
            msg=message(cat[k])
            self.assertEqual(prompt['mode'],'deepseek')
            self.assertEqual(prompt['prompt_sha256'],digest(msg[0]['content']))
            self.assertEqual(prompt['data'],json.loads(msg[1]['content']))
            ev=read(ensure(root/'live'/k/'prompt-evidence.json',parent['prompts'][k]))[0]
            self.assertEqual(ev['effective'],digest(msg[0]['content']+GUIDE))
    def test_entry_imports(self):
        import audit,worker,gate
        self.assertTrue(callable(audit.publish) and callable(worker.build) and callable(gate.supervise))
if __name__=='__main__':unittest.main()
