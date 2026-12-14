import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_framework.multi_task import load_sources, run_multi


class MultiTaskTests(unittest.TestCase):
    def setUp(self):
        work=Path(__file__).resolve().parents[2]/'work/mcp-temp'
        work.mkdir(parents=True,exist_ok=True)
        temp=TemporaryDirectory(dir=work)
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.bridge=Mock(run_dir=self.root,tools={})
        self.llm=Mock()
        self.sources={'A':dict(before=self.root/'before.png',after=self.root/'after.png')}
        for file in self.sources['A'].values():
            file.touch()
        self.goals=[dict(source='A',task=t,operation='detect',requirement='standard') for t in ('T01','T02')]
        p=patch('agent_framework.multi_task.run_adaptive')
        self.runner=p.start()
        self.addCleanup(p.stop)
        self.runner.return_value=dict(calls=2,deliveries=[],status='completed',reason='ok')

    def execute(self,budget=6):
        self.llm.chat.return_value=json.dumps(dict(goals=self.goals))
        return run_multi(self.bridge,self.llm,'two tasks',self.sources,max_calls=budget)

    def test_reserve_calls_and_separate_paths(self):
        trace=self.execute()
        self.assertEqual(trace['calls'],4)
        self.assertEqual(trace['status'],'completed')
        a,b=self.runner.call_args_list
        self.assertEqual(a.kwargs['max_calls'],4)
        self.assertNotEqual(a.args[0].run_dir,b.args[0].run_dir)
        self.assertNotIn('before.png',str(self.llm.chat.call_args))

    def test_budget_chain(self):
        self.sources['B']=dict(manifest=self.root/'before.png',update=self.root/'after.png')
        self.goals[1].update(source='B',task='T07',operation='chain')
        self.assertEqual(self.execute(5)['status'],'budget_exhausted')
        self.runner.assert_not_called()

    def test_untrusted_path(self):
        self.goals[1]['before']='elsewhere'
        self.assertEqual(self.execute()['status'],'needs_review')
        self.runner.assert_not_called()

    def test_missing_source(self):
        self.goals[1]['source']='B'
        self.assertEqual(self.execute()['status'],'needs_input')
        self.runner.assert_not_called()

    def test_reject_duplicates(self):
        self.goals[1]=self.goals[0]
        self.assertEqual(self.execute()['status'],'needs_review')
        self.runner.assert_not_called()

    def test_unsupported_second_task(self):
        self.goals[1]['requirement']='unsupported'
        self.assertEqual(self.execute()['status'],'unsupported')
        self.runner.assert_not_called()

    def test_partial(self):
        self.runner.side_effect=[dict(calls=1,status='failed',reason='tool_error',deliveries=[]),
                                 dict(calls=2,status='completed',reason='ok',deliveries=[])]
        result=self.execute()
        self.assertEqual(result['status'],'partial')
        self.assertEqual(result['calls'],3)

    def test_bundle_paths(self):
        p=self.root/'inputs.json'
        p.write_text('{"A":{"before":"before.png","after":"after.png"}}')
        self.assertEqual(load_sources(p)['A']['before'],str(self.root/'before.png'))
        p.write_text('{"A":{"before":"before.png","confirm_alignment":"false"}}')
        with self.assertRaises(ValueError):
            load_sources(p)
