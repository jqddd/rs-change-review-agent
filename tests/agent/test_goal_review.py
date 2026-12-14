import unittest
import hashlib
import json
from pathlib import Path
import tempfile
from agent_framework.goal_review import detector_gate,run_goal_review


class GoalGateTests(unittest.TestCase):
    def test_native_rgb_without_optional_geo_or_dates_can_pass(self):
        selection = {'candidates':[{'tool':'crop','status':'precheck_passed','remaining_checks':[]}]}
        self.assertTrue(detector_gate(selection,'crop',True)['allowed'])


class GoalWorkflowTests(unittest.TestCase):
    def test_task_dictionary_is_present_and_checked_execution_follows(self):
        root = Path(__file__).resolve().parents[2]/'work/mcp-temp'
        root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as directory:
            folder = Path(directory)
            image = folder/'input.png'
            image.write_bytes(b'\x89PNG\r\n\x1a\nfixture')
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            profile = {'before':{'sha256':digest,'size':[512,512],'mode':'RGB','dtype':'uint8'},
                       'after':{'sha256':digest,'size':[512,512],'mode':'RGB','dtype':'uint8'},
                       'alignment':{'status':'unknown','method':'phase',
                                    'input_metadata':{'image_before':{'path':'Z:/private-source/file.png'}},
                                    'feature_check':{'path':'secret-source'}}}
            calls = []
            testcase = self

            class Bridge:
                run_dir = folder
                tools = {'crop':{'description':'crop change','input_schema':{}},
                         'rs_analyze_image_pair':{},'rs_select_change_tools':{}}

                def invoke(self,tool,arguments):
                    calls.append(tool)
                    if tool=='rs_analyze_image_pair':
                        return {'ok':True,'result':{'diagnostics':profile,'artifacts':[{'kind':'run_record','path':str(folder/'profile.json')}]}}
                    if tool=='rs_select_change_tools':
                        testcase.assertEqual(arguments['task_id'],'T06')
                        return {'ok':True,'result':{'diagnostics':{'candidates':[{'tool':'crop','status':'precheck_passed','remaining_checks':[]}]}}}
                    return {'ok':True,'result':{'artifacts':[]}}

            class LLM:
                def chat(self,messages):
                    testcase.assertIn('T06',messages[0]['content'])
                    testcase.assertIn('耕地/土地覆盖转换',messages[0]['content'])
                    testcase.assertEqual(sum(p['type']=='image_url' for p in messages[1]['content']),2)
                    payload = json.dumps(messages)
                    testcase.assertNotIn('private-source',payload)
                    testcase.assertNotIn('secret-source',payload)
                    testcase.assertIn('phase',payload)
                    return json.dumps({'task_id':'T06','preferred_tool':'crop','reason':'crop target'})

            result = run_goal_review(Bridge(),LLM(),'检测耕地变化',image,image,confirm_alignment=True)
            self.assertEqual(result['status'],'completed')
            self.assertEqual(calls,['rs_analyze_image_pair','rs_select_change_tools','crop'])

    def test_damage_manifest_requirement_blocks_plain_rgb(self):
        selection = {'candidates':[{'tool':'damage','status':'incompatible',
                                   'missing_conditions':['analysis_manifest'],'reasons':['Requires task-specific manifest']}]}
        result = detector_gate(selection,'damage',True)
        self.assertFalse(result['allowed'])
        self.assertIn('analysis_manifest',result['missing'])

    def test_task_mismatch_cannot_be_executed(self):
        self.assertFalse(detector_gate({'candidates':[]},'other',True)['allowed'])

    def test_alignment_declaration_does_not_override_failed_precheck(self):
        selection = {'candidates':[{'tool':'crop','status':'incompatible','reasons':['Input alignment check failed']}]}
        self.assertFalse(detector_gate(selection,'crop',True)['allowed'])

    def test_unknown_alignment_requires_explicit_declaration(self):
        selection = {'candidates':[{'tool':'crop','status':'precheck_passed','remaining_checks':['Independent alignment evidence']}]}
        self.assertFalse(detector_gate(selection,'crop',False)['allowed'])
        self.assertTrue(detector_gate(selection,'crop',True)['allowed'])


if __name__=='__main__':unittest.main()
