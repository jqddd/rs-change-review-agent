import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from agent_framework.input_review import (run_checked, quality_issue, GRID, QUALITY,
                                          PROFILE, REGISTER, sha)


class TestInputReview(unittest.TestCase):
    def setUp(self):
        folder=Path(__file__).resolve().parents[2]/'work/mcp-temp'
        folder.mkdir(parents=True,exist_ok=True)
        temp=tempfile.TemporaryDirectory(dir=folder)
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.bridge=Mock(run_dir=self.root,tools=dict.fromkeys([GRID,QUALITY,PROFILE,REGISTER]))
        self.bridge.invoke.side_effect=self.invoke
        self.a,self.b=self.root/'a',self.root/'b'
        self.a.write_bytes(b'a')
        self.b.write_bytes(b'b')
        self.full=False
        self.states=['aligned']
        self.flags=[]
        self.size=256
        self.plan=dict(task='T02',operation='detect',requirement='standard')
        self.runner=Mock(return_value=dict(stages=[],status='completed'))
        p=patch('agent_framework.input_review.run_adaptive',self.runner)
        p.start()
        self.addCleanup(p.stop)

    def invoke(self,tool,args):
        meta=dict(width=self.size,height=self.size,bands=3,dtype=['uint8'],crs=None,nodata=[None])
        files=[]
        if tool==GRID:
            d=dict(same_grid_metadata=True,before=meta,after=meta)
        elif tool==QUALITY:
            d=dict(heuristic_flags=self.flags)
            files=['quality_measurements']
        elif tool==PROFILE:
            d={k:dict(sha256=sha(args['image_'+k])) for k in ('before','after')}
            d['alignment']=dict(status=self.states.pop(0))
        elif tool==REGISTER:
            d=dict(status='registered',direct_full_valid_detector_input=self.full)
            files=['valid_mask','registered_image']
        artifacts=[]
        hashes=[]
        for kind in files:
            path=self.root/kind
            path.write_text(kind,encoding='utf8')
            artifacts.append(dict(kind=kind,path=str(path)))
            hashes.append(dict(path=str(path),sha256=sha(path)))
        return dict(tool=tool,ok=True,result=dict(diagnostics=d,artifacts=artifacts),verified_artifacts=hashes)

    def execute(self,**kwargs):
        return run_checked(self.bridge,None,'test',before=self.a,after=self.b,intent=self.plan,**kwargs)

    def test_budget_shared(self):
        self.execute(max_calls=6)
        self.assertEqual(self.runner.call_args.kwargs['max_calls'],3)
        self.assertEqual(self.runner.call_args.kwargs['after'],str(self.b))

    def test_no_detector_budget(self):
        self.assertEqual(self.execute(max_calls=4)['status'],'budget_exhausted')
        self.runner.assert_not_called()

    def test_unknown_needs_evidence(self):
        self.states=['unknown']
        self.assertEqual(self.execute()['reason'],'alignment_not_confirmed')
        self.runner.assert_not_called()

    def test_unknown_with_evidence(self):
        self.states=['unknown']
        self.assertTrue(self.execute(confirm_alignment=True)['input_review']['relied_on_caller'])
        self.assertTrue(self.runner.call_args.kwargs['confirm_alignment'])

    def test_partial_never_detected(self):
        self.states=['misaligned']
        r=self.execute(confirm_alignment=True)
        self.assertEqual(r['reason'],'registration_created_partial_coverage')
        self.assertIn('valid_mask',r['input_review'])
        self.runner.assert_not_called()

    def test_recheck(self):
        self.full=True
        self.states=['misaligned','aligned']
        self.execute()
        self.assertEqual(self.runner.call_args.kwargs['after'],str(self.root/'registered_image'))
        self.assertEqual(self.runner.call_args.kwargs['max_calls'],3)

    def test_alignment_claim_cannot_override_failed_recheck(self):
        self.full=True
        self.states=['misaligned','unknown']
        self.assertEqual(self.execute(confirm_alignment=True)['reason'],'registration_recheck_inconclusive')
        self.runner.assert_not_called()

    def test_no_implicit_resize(self):
        self.size=512
        self.assertEqual(self.execute()['reason'],'requires_native_rgb256')
        self.runner.assert_not_called()

    def test_quality(self):
        self.flags=['pair.after_has_lower_gradient_metrics']
        self.assertIsNone(quality_issue(self.flags))
        self.flags.append('after.low_laplacian_variance_screening')
        self.assertEqual(self.execute()['reason'],'suspected_sharpness_loss')
        self.runner.assert_not_called()

    def test_no_other_tasks(self):
        self.plan['task']='T04'
        self.assertEqual(self.execute()['status'],'unsupported')
        self.bridge.invoke.assert_not_called()
