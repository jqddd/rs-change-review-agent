"""Human-only M3 motion diagnostics. Verify the limits as well as the successful path."""
import unittest
from unittest.mock import Mock, patch
from dataclasses import replace
import numpy as np
import agent_framework.m3_context_review as route
from agent_framework.m3_dispatch import Conditions, Unavailable
from algorithms.registration.local_flow import residual_flow

HOST = Conditions(True,True,True,True,True,True)
BASE = dict(accepted=False,repaired=False,raw="unknown",grade="motion_risk",action="review_region")


class MotionContextTests(unittest.TestCase):
    def setUp(self):
        self.a=np.zeros((512,512,3),np.uint8)
        self.baseline=Mock(return_value=BASE.copy())
        self.measure=self.stub("context_measure", {"periodic":False})
        self.offset=self.stub("candidate", ("possible_translation",[4,5]))
        self.audit=self.stub("postcheck",dict(usable=True,reason="review_only"))
        self.flow=self.stub("residual_flow",dict(usable=True,votes=2))

    def stub(self,name,value):
        obj=patch.object(route,name,return_value=value)
        self.addCleanup(obj.stop)
        return obj.start()

    def trial(self,host=HOST,budget=4):
        result=route.context_review(self.a,self.a,128,128,self.baseline,host,budget=budget)
        self.assertFalse(result["publishable"] or result["alignment_verified"])
        self.assertIsNone(result["offset"])
        return result

    def test_authority_unchanged(self):
        d=self.trial()
        self.assertEqual(d["action"],"review")
        self.assertEqual(d["suggested_sampling_offset"],[4,5])
        self.assertEqual(d["calls"],["m3","context","local_residual","lk"])
        self.assertEqual(self.baseline.return_value,BASE)

    def test_preconditions(self):
        for name in ("source_verified","grid_comparable","quality_usable","full_support","allow_preview"):
            self.assertEqual(self.trial(replace(HOST,**{name:False}))["action"],"stop")
        self.baseline.assert_not_called()
        self.assertEqual(self.trial(replace(HOST,allow_translation=False))["reason"],"translation_not_permitted")
        self.measure.assert_not_called()

    def test_invalid_target(self):
        self.a=np.zeros((255,255,3),np.uint8)
        self.assertEqual(self.trial()["reason"],"invalid_frame")
        self.baseline.assert_not_called()

    def test_small_target_cannot_generate_context(self):
        self.a=np.zeros((384,384,3),np.uint8)
        self.assertEqual(self.trial()["reason"],"missing_context")
        self.measure.assert_not_called()

    def test_decision_is_never_overridden(self):
        for changes in (dict(grade="verified",accepted=True),dict(grade="local_conflict"),dict(raw="refused"),
                        dict(grade="misaligned"),dict(grade="repair_failed"),dict(grade="unresolved"),
                        dict(raw="mismatch"),dict(action="estimate"),dict(action="stop")):
            self.baseline.return_value=dict(BASE,**changes)
            self.assertIsNone(self.trial()["suggested_sampling_offset"])
        self.measure.assert_not_called()

    def test_budget(self):
        for n in range(4):
            d=self.trial(budget=n)
            self.assertEqual(len(d["calls"]),n)
            self.assertIsNone(d["suggested_sampling_offset"])
            self.assertEqual(d["reason"],"budget_exhausted")
        for n in (True,-1,1.0,11):
            with self.assertRaises(ValueError):
                self.trial(budget=n)

    def test_periodic_image(self):
        self.offset.return_value=("periodic",None)
        self.assertEqual(self.trial()["reason"],"periodic")
        self.audit.assert_not_called()

    def test_local_conflicts(self):
        self.audit.return_value=dict(usable=False,reason="small_patch_motion")
        self.assertEqual(self.trial()["reason"],"small_patch_motion")
        self.flow.assert_not_called()

    def test_no_identity_estimate_or_oversized_warp(self):
        for offset in ([0,0],[12,12],[True,4],[float("nan"),6]):
            self.offset.return_value=("possible_translation",offset)
            self.assertEqual(self.trial()["reason"],"no_supported_translation")
        self.audit.assert_not_called()

    def test_flow_is_a_veto(self):
        for votes in (-1,None,True,8,20):
            self.flow.return_value=dict(usable=True,votes=votes)
            self.assertIsNone(self.trial()["suggested_sampling_offset"])
        self.flow.return_value=dict(usable=False,votes=0)
        self.assertEqual(self.trial()["reason"],"flow_unavailable")

    def test_unavailable(self):
        self.measure.side_effect=Unavailable()
        self.assertEqual(self.trial()["reason"],"unavailable")
        self.audit.assert_not_called()

    def test_bad_receipt(self):
        self.baseline.return_value={}
        self.assertEqual(self.trial()["action"],"stop")
        self.measure.assert_not_called()

    def test_target_frame_sampling(self):
        a=np.zeros((900,768,3),np.uint8)
        res=route.context_review(a,a,512,198,self.baseline,HOST)
        self.assertEqual(res["evidence"]["bounds"],[256,70,512,512])
        self.assertEqual(res["reason"],"missing_border")
        self.flow.assert_not_called()


class FlowTests(unittest.TestCase):
    def test_static_is_not_a_veto(self):
        a=np.random.default_rng(10).integers(0,256,(256,256,3),dtype=np.uint8)
        self.assertEqual(residual_flow(a,a)["votes"],0)

    def test_cluster_is_a_veto(self):
        a=np.random.default_rng(5).integers(0,256,(256,256,3),dtype=np.uint8)
        b=a.copy()
        b[96:160,96:160]=a[96:160,91:155]
        info=residual_flow(a,b)
        self.assertTrue(info["usable"])
        self.assertGreaterEqual(info["votes"],8)
        self.assertAlmostEqual(info["point"][2],5.,delta=.5)

    def test_check_native_scale(self):
        a=np.zeros((512,512,3),np.uint8)
        with self.assertRaises(ValueError):
            residual_flow(a,a)
