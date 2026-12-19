"""M3 scheduling invariants. No labels, weights, external service or credentials."""
from dataclasses import replace
from math import nan
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from agent_framework.m3_dispatch import Conditions, Policy, Unavailable, dispatch
from agent_framework.m3_policy import GRID_POLICY, measurement_advice
from agent_framework.m3_schedule import needs_grid, phase_may_use_grid
from algorithms.registration.context_audit import candidate, context_measure
from algorithms.registration.motion import apply_translation, fit_points, single
from algorithms.registration.proposals import proposal
from algorithms.registration.residual import measure_residual
from algorithms.registration.structural import gray, inspect


ALLOW=Conditions(True,True,True,True,True,True)


def observations(dx=0.,suspect=False):
    return {
        "phase":dict(dx=dx,dy=0.,response=.65,candidate=[dx,0]),
        "ncc":dict(valid=True,dx=dx,dy=0.,candidate=[dx,0],hull=.23,ratio=.85,inliers=11,drift=.18),
        "residual":dict(supported=True,offset=[dx,0],evidence=dict(conflict=False,reason="measured",
                        cells=10,near=9 if suspect else 10,fraction=.9 if suspect else 1.,
                        quadrants=4,hull=.31)),
        "loftr":dict(valid=True,inliers=91,unique=120,ratio=91/120,hull=.51,
                     local_votes=1,dx=dx,dy=0.,drift=.2),
    }


def run_case(obs,host=ALLOW,**kw):
    called=[]
    def measure(name,detail):
        called.append(name)
        if name=="residual":
            if detail[0]!="ncc":
                raise AssertionError("Unexpected measurement")
        if isinstance(obs[name],Exception):
            raise obs[name]
        return obs[name]
    rec=dispatch(measure,host,**kw)
    if called!=[x["name"]for x in rec["calls"]]:
        raise AssertionError("Hidden calls")
    if rec["publishable"] or rec["alignment_verified"]:
        raise AssertionError("No preview may certify registration")
    return rec,called


class TestDispatch(unittest.TestCase):
    def test_independent_host_conditions(self):
        for flag in ("source_verified","grid_comparable","quality_usable","full_support","allow_preview"):
            for value in (False,None,1,"true"):
                with self.subTest(key=flag,value=value):
                    r,calls=run_case({},replace(ALLOW,**{flag:value}))
                    self.assertEqual((r["action"],calls),("stop",[]))

    def test_fast_path_never_loads_neural_matcher(self):
        r,calls=run_case(observations())
        self.assertEqual(r["action"],"estimate")
        self.assertEqual(calls,["phase","ncc","residual"])
        f,calls=run_case(observations(),mode="fixed_all")
        self.assertEqual(f["action"],r["action"])
        self.assertEqual(calls,["phase","ncc","loftr","residual"])

    def test_selective_reviewer_and_budget(self):
        obs=observations(5.,True)
        r,calls=run_case(obs,budget=4)
        self.assertEqual(calls,["phase","ncc","residual","loftr"])
        self.assertEqual((r["action"],r["offset"]),("correct",[5,0]))
        for n in range(4):
            r,calls=run_case(obs,budget=n)
            self.assertEqual((r["reason"],len(calls)),("budget_exhausted",n))
            self.assertIsNone(r["offset"])
        with self.assertRaises(ValueError):
            dispatch(None,ALLOW,budget=True)
        with self.assertRaises(ValueError):
            Policy(alternates=("loftr",))

    def test_residual_contradiction_cannot_be_overridden(self):
        obs=observations(5.,True)
        obs["residual"]["evidence"]=dict(conflict=True,reason="regional_motion")
        r,calls=run_case(obs)
        self.assertEqual(r["action"],"review")
        self.assertNotIn("loftr",calls)
        self.assertIsNone(r["offset"])

    def test_no_candidate_on_failed_secondary_check(self):
        for obs2 in (Unavailable(),dict(valid=False),dict(observations()["loftr"],dx=-4),
                     dict(observations()["loftr"],local_votes=4)):
            obs=observations(0.,True)
            obs["loftr"]=obs2
            r,_=run_case(obs)
            self.assertEqual(r["reason"],"independent_check_failed")
            self.assertIsNone(r["offset"])

    def test_unsupported_repair(self):
        obs=observations(-4.)
        r,calls=run_case(obs,replace(ALLOW,allow_translation=False))
        self.assertEqual((r["reason"],len(calls)),("translation_not_permitted",2))
        obs["residual"]["supported"]=False
        r,_=run_case(obs)
        self.assertEqual((r["reason"],r["offset"]),("missing_real_border",None))

    def test_invalid_evidence(self):
        obs=observations()
        obs["phase"]["dx"]=nan
        self.assertEqual(run_case(obs)[0]["action"],"stop")
        obs=observations()
        obs["residual"]["offset"]=[-1,1]
        self.assertEqual(run_case(obs)[0]["action"],"stop")
        obs=observations()
        obs["ncc"]["dx"]=4.2
        self.assertEqual(run_case(obs)[0]["action"],"stop")
        obs=observations()
        obs["ncc"]["drift"]=3.
        self.assertEqual(run_case(obs)[0]["reason"],"not_a_safe_translation")

    def test_supplement_cannot_undo_a_base_conflict(self):
        for m in [dict(raw="refused",grade="local_conflict",action="review_region"),
                  dict(raw="unknown",grade="motion_risk",action="review_region"),
                  dict(raw="misaligned",grade="repair_failed",action="request_border"),
                  dict(raw="unknown",grade="unresolved",action="request_evidence",grid_reason="missing_grid")]:
            r,calls=run_case({"m3":m},mode="supplement")
            self.assertEqual((r["reason"],calls),("retain_hold",["m3"]))


class TestGeometricMeasurements(unittest.TestCase):
    def setUp(self):
        self.pixels=np.random.default_rng(173).integers(0,255,(288,288,3),dtype=np.uint8)

    def test_real_sampling_and_sign(self):
        b=self.pixels
        chip=b[16:272,16:272]
        shifted=b[16:272,10:266]
        self.assertTrue(np.array_equal(chip,apply_translation(b,10,16,[6,0])))
        self.assertIsNone(apply_translation(shifted,0,0,[6,0]))
        self.assertIsNone(apply_translation(shifted,0,0,[-.1,0]))
        self.assertIsNone(apply_translation(shifted,0,0,[0,.2]))
        self.assertFalse(measure_residual(chip,chip)["conflict"])

    def test_degenerate_matches_do_not_create_support(self):
        pts=[[10.,10.,10.,10.]]*40
        self.assertFalse(fit_points(pts)["valid"])
        with self.assertRaises(ValueError):
            fit_points([[nan]*4])
        src=np.array([[x,y]for x in (30.,125.,200.)for y in (20.,95.,215.)])
        m=fit_points(np.column_stack([src,src+[4.,-2.]]))
        self.assertEqual(single("sift",m),"correct")
        self.assertEqual(proposal("sift",m),[4,-2])
        theta=np.deg2rad(2.)
        rot=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
        m=fit_points(np.column_stack([src,(src-127.5)@rot+127.5]))
        self.assertIsNone(proposal("sift",m))

    def test_context_does_not_certify_a_blank_center(self):
        m=dict(periodic=False,inner=dict(count=0),outer=dict(count=29))
        self.assertIsNone(candidate(m,True)[1])
        m=dict(periodic=False,inner=dict(count=8,n=7,fraction=.875,d=[5,0],span=154,strong_out=0),
               outer=dict(count=36,n=36,fraction=1,d=[0,0],span=385))
        self.assertEqual(candidate(m,True)[0],"center_ring_disagreement")
        with self.assertRaises(ValueError):
            context_measure(self.pixels,self.pixels,0,0)

    def test_lazy_v2_gate(self):
        from algorithms.registration.estimate import estimate_grid
        a=gray(self.pixels[:256,:256])
        b=gray(self.pixels[5:261,5:261])
        for y in (a,b,np.zeros_like(a)):
            m=inspect(a,y)
            if not needs_grid(m) and m["status"]=="unknown":
                def advice(x):
                    return measurement_advice(x,verified=False,repaired=False,
                                              repair_reason=None,policy=GRID_POLICY)
                self.assertEqual(advice(m),advice(dict(m,rigid=dict(m["rigid"],estimate_grid=estimate_grid(a,y)))))
        self.assertFalse(phase_may_use_grid({"status":"misaligned"}))
        self.assertTrue(phase_may_use_grid({"status":"unknown"}))
        phase=dict(implementation="scene_m3_structure_3",status="unknown",proposal={},
                   global_phase={"response":.6,"dx":4,"dy":0})
        self.assertFalse(phase_may_use_grid(phase))

    def test_rigid_service_default_is_preserved(self):
        from mcp_services.scene_review import geometry_server as g
        high=dict(implementation="scene_m3_structure_3",status="unknown",
                  reason="insufficient_reciprocal_landmarks",anchors=[dict(dx=-5,dy=0)])
        with patch.object(g,"_read",return_value=(np.zeros((256,256),np.float32),{})), \
             patch.object(g,"inspect_rigid",side_effect=lambda a,b:dict(high)), \
             patch("algorithms.registration.estimate.estimate_grid",return_value={"grid":1}) as mock:
            raw=g.alignment_verify_rigid("a","b",estimate_support=True)
            lazy=g.alignment_verify_rigid("a","b",estimate_support=True,only_if_useful_v2=True)
            self.assertIn("estimate_grid",raw)
            self.assertNotIn("estimate_grid",lazy)
            mock.assert_called_once()


if __name__=="__main__":
    unittest.main()
