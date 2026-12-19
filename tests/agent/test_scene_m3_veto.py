"""Counterfactual review flags never open the V2 gate or suppress hard holds."""
import unittest
from agent_framework.m3_veto import advise


class VetoTests(unittest.TestCase):
    def test_held_does_not_consume_an_extra_algorithm(self):
        for state in ("stop","review_region","request_border","request_evidence"):
            rec=advise(dict(action=state,accepted=False),None,None)
            self.assertFalse(rec["publishable"])
            self.assertEqual(rec["calls"],[])

    def test_repaired_uses_actual_proposal(self):
        base=dict(action="detect_repaired",accepted=True,repaired=True,offset=[3.5,-1])
        def check(d):
            self.assertEqual(d,[3.5,-1])
            return dict(conflict=True)
        self.assertTrue(advise(base,check,None)["flagged"])

    def test_reviewer_can_only_flag(self):
        base=dict(action="estimate",accepted=False,repaired=False)
        def residual(d):
            self.assertEqual(d,[0,0])
            return dict(reason="measured",conflict=False,cells=12,near=10)
        for votes,expected in ((3,False),(4,True),(10,True)):
            def match():
                return dict(valid=True,ratio=.55,inliers=110,unique=200,hull=.54,local_votes=votes)
            note=advise(base,residual,match)
            self.assertEqual(note["flagged"],expected)
            self.assertFalse(note["approved"])
            self.assertFalse(note["publishable"])
            self.assertEqual(note["calls"],["residual","loftr"])
        self.assertEqual(advise(base,residual,lambda:None)["status"],"review_inconclusive")


if __name__=="__main__":
    unittest.main()
