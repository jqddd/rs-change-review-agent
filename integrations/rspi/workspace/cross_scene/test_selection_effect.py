"""Tests with deliberately unreal counts. No user data, private files or model calls."""
import unittest
from copy import deepcopy
import selection_effect as effect
import recount

class Ranking(unittest.TestCase):
    def setUp(self):
        self.decisions=[]
        self.series={}
        for i,domain in enumerate(recount.SOURCES):
            small=domain in recount.SMALL
            registry=effect.SMALL if small else effect.LARGE
            duo=domain in ("road","land256")
            tool=effect.CF if domain=="road" else next(iter(registry))
            candidates=[effect.CF,effect.BIFA] if duo else [tool]
            row=dict(id=str(i),domain=domain,candidates=" | ".join(candidates),eligible=str(len(candidates)),
                     selected=tool,binary_available="True")
            scores={m:(1,4,4,20) for m in recount.MODELS}
            scores[registry[tool]]=(5,0,0,24)
            scores["agent"]=scores[registry[tool]]
            self.decisions.append(row)
            self.series[str(i)]=dict(domain=domain,methods=scores)
        self.decisions.append(dict(id="skipped",domain="crop",eligible="0",candidates="",selected="",binary_available="False"))
    def test_changes_only_shared_duo(self):
        q=effect.compare(self.decisions,self.series)
        self.assertEqual((q["shared"],q["requests"],q["multi"],q["swapped_set"]),(6,7,2,2))
        self.assertAlmostEqual(q["agent"],1)
        self.assertAlmostEqual(q["always_bifa"],.84)
        self.assertAlmostEqual(q["always_cf"],.92)
        self.assertAlmostEqual(q["ranking_gap"],.08)
        self.assertAlmostEqual(q["total_gap"],q["first_stage_gap"]+q["ranking_gap"])
    def test_no_switch(self):
        for r in self.decisions:
            if r["selected"]:
                r.update(candidates=r["selected"],eligible="1")
        q=effect.compare(self.decisions,self.series)
        self.assertEqual(q["ranking_gap"],0)
        self.assertEqual(q["swapped_set"],0)
    def test_inconsistent_records(self):
        for update in (dict(selected="bad"),dict(domain="crop"),dict(selected=effect.BIFA),dict(eligible="1")):
            r=deepcopy(self.decisions)
            r[0].update(update)
            with self.assertRaises(ValueError):effect.compare(r,self.series)
        with self.assertRaises(ValueError):effect.compare(self.decisions[1:],self.series)
        with self.assertRaises(ValueError):effect.compare(self.decisions+self.decisions,self.series)
if __name__=="__main__":unittest.main()
