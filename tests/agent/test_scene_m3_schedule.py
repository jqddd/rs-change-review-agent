"""Eager and lazy V2 must agree, including the arguments seen by both MCP services."""
import unittest
from unittest.mock import patch
import numpy as np

from agent_framework.m3_policy import GRID_POLICY, measurement_advice
from agent_framework.m3_schedule import needs_grid, phase_may_use_grid
from mcp_services.scene_review import geometry_server


def example(phase_dx=0, anchor_dx=0):
    return dict(status="unknown",phase=dict(implementation="scene_m3_structure_3",status="unknown",
                proposal={},global_phase=dict(response=.6,dx=phase_dx,dy=0)),
                rigid=dict(implementation="scene_m3_structure_3",status="unknown",
                       reason="insufficient_reciprocal_landmarks",
                       anchors=[dict(x=60,y=50,dx=anchor_dx,dy=0)]))


def advice(initial):
    return measurement_advice(initial,verified=False,repaired=False,repair_reason=None,policy=GRID_POLICY)


class ScheduleTests(unittest.TestCase):
    def test_hard_movement_veto(self):
        for phase,rigid in ((-4,0),(0,4.01),(3,3.1)):
            initial=example(phase,rigid)
            self.assertFalse(needs_grid(initial))
            use=(phase_may_use_grid(initial["phase"])
                 and geometry_server.rigid_may_use_grid(initial["rigid"]))
            self.assertFalse(use)
            fixed=advice(initial)
            initial["rigid"]["estimate_grid"]=dict(periodic=True)
            self.assertEqual(fixed,advice(initial))
            self.assertEqual(fixed["level"],"motion_risk")

    def test_grid_could_still_veto(self):
        initial=example(.4,.3)
        self.assertTrue(phase_may_use_grid(initial["phase"]))
        self.assertTrue(geometry_server.rigid_may_use_grid(initial["rigid"]))
        self.assertTrue(needs_grid(initial))
        initial["rigid"]["estimate_grid"]=dict(method="reciprocal_grid_v2",matches=[],
                                              periodic=False,local_motion=[dict(x=10,y=11,size=14)])
        self.assertEqual(advice(initial)["level"],"local_conflict")

    def test_empty_evidence_does_not_shortcut(self):
        initial=example()
        initial["rigid"]["anchors"]=[]
        initial["phase"]["global_phase"]["response"]=.1
        self.assertTrue(needs_grid(initial))
        self.assertTrue(phase_may_use_grid(initial["phase"]))
        self.assertTrue(geometry_server.rigid_may_use_grid(initial["rigid"]))

    def test_corner_and_periodic_veto(self):
        initial=example()
        initial["rigid"]["corner_check"]=dict(anchors=[dict(dx=3.05,dy=0,x=15,y=15)])
        self.assertFalse(geometry_server.rigid_may_use_grid(initial["rigid"]))
        self.assertFalse(needs_grid(initial))
        initial=example()
        initial["phase"]["proposal"]["reason"]="ambiguous_periodic_pattern"
        self.assertFalse(phase_may_use_grid(initial["phase"]))
        self.assertFalse(needs_grid(initial))

    def test_inclusive_limit_does_not_change_policy(self):
        initial=example(3.,3.)
        self.assertTrue(phase_may_use_grid(initial["phase"]))
        self.assertTrue(geometry_server.rigid_may_use_grid(initial["rigid"]))
        self.assertTrue(needs_grid(initial))

    def test_direct_mcp_requests_preserve_eager_option(self):
        g=geometry_server
        with patch.object(g,"_read",return_value=(np.zeros((256,256),np.float32),{})), \
             patch.object(g,"inspect_rigid",side_effect=lambda a,b:example(0,4)["rigid"]), \
             patch("algorithms.registration.estimate.estimate_grid",return_value={}) as grid:
            default=g.alignment_verify_rigid("a","b")
            eager=g.alignment_verify_rigid("a","b",estimate_support=True)
            lazy=g.alignment_verify_rigid("a","b",estimate_support=True,only_if_useful_v2=True)
            self.assertNotIn("estimate_grid",default)
            self.assertIn("estimate_grid",eager)
            self.assertNotIn("estimate_grid",lazy)
            grid.assert_called_once()


if __name__=="__main__":
    unittest.main()
