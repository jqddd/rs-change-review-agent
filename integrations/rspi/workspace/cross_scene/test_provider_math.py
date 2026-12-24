"""Small, independent control cases. The real archives are read-only and not required."""
import unittest
from copy import deepcopy
import ds_usage as u
import provider_math as p
import policy_compare as sched

class Evidence(unittest.TestCase):
    def test_cue_gate(self):
        pats=[(2,"road"),(5,"forest")]
        goal,choices=sched.route("pair","new forest",pats)
        self.assertEqual((goal,choices["single"],choices["manifest"]),("T05","rules","agent"))
        goal,choices=sched.route("manifest","forest or ROAD",pats)
        self.assertEqual((goal,choices["single"],choices["manifest"]),("T02","agent","rules"))
        self.assertEqual(sched.route("manifest","none",pats)[1]["manifest"],"agent")
        with self.assertRaises(ValueError):sched.route("private","forest",pats)
    def test_full_support(self):
        def record(x,y):
            return dict(domain="forest",pos=x[0]+x[2],side=2,masks=dict(a=x,b=y))
        best=(1,0,0,3);miss=(0,0,1,3);z=(0,0,0,4);fp=(0,1,0,3)
        data={"x":record(best,miss),"y":record(miss,best),"f":record(z,fp),"a":record(best,best),"m":record(best,best)}
        del data["m"]["masks"]["a"]
        v=p.pair_counts(data,"a","b")
        self.assertEqual([v[k] for k in ("win","loss","tie","empty","n","peer_pixels","agent_pixels")],[1,1,1,1,4,1,0])
        data["y"]=record(miss,fp)
        with self.assertRaises(ValueError):p.pair_counts(data,"a","b")
    def test_outcomes(self):
        valid=dict(task="T03",question="二值",domain="land256",planner_calls="1",mcps="2",model_calls="1",
           correct_delivery="True",automatic="False",correct_task="True",has_product="True",binary_available="True")
        absent=dict(valid,has_product="False",binary_available="False",correct_delivery="False")
        wrong=dict(valid,question="综合",correct_task="False",correct_delivery="False")
        tally=p.measurements(dict(a=valid,b=absent,c=wrong))
        self.assertEqual([tally[x]for x in ("correct_delivery","automatic","missing","off","review","binary_available")],[1,0,1,1,1,2])
        self.assertAlmostEqual(tally["by_task"],1/3)
        self.assertAlmostEqual(tally["by_question"],.25)
    def test_charge_model(self):
        z=dict(input=300,output=12,hits=101,misses=199,upper=4*101+200*199+800*12,api=1,restored=0)
        u.charge(z)
        for k in ("input","output","hits","misses","upper"):
            with self.assertRaises(ValueError):u.charge(dict(z,**{k:z[k]+1}))
        with self.assertRaises(ValueError):u.charge(dict(z,api=0))
    def test_uncertain_costs_included(self):
        reports={};panels={};totals=p.Counter()
        for name,n in u.N.items():
            row=dict(input=2*n,output=n,hits=n,misses=n,upper=1004*n,api=n,restored=0)
            reports[name]=dict(job=name,usage=row,served={"flash":n})
            info=dict(n=n,attempts=n+1,choices=0,held=1,reserve=25_000,maximum=row["upper"]+25_000)
            panels[name]=dict(**info,failed={"disconnect":1},usage=row)
            totals.update(row);totals.update(info)
        book=dict(panels=panels,totals=dict(totals),unit=u.UNIT,cap=u.MAX,rates=u.PRICES)
        self.assertEqual(u.check_public(book,reports)["reserve"],100_000)
        for field in ("held","maximum","attempts","upper"):
            altered=deepcopy(book);altered["totals"][field]-=1
            with self.assertRaises(ValueError):u.check_public(altered,reports)
        altered=deepcopy(book);altered["panels"]["dsprobe"]["reserve"]=0
        with self.assertRaises(ValueError):u.check_public(altered,reports)
    def test_same_control_grid(self):
        v=dict(domain="land256",side=256,parent="x",pos=1,masks={k:(1,0,0,65535)for k in p.cm.FIXED})
        left={"k":v};right=deepcopy(left)
        p.same_controls(left,right)
        right["k"]["masks"]["tie_vote"]=(0,0,1,65535)
        with self.assertRaises(ValueError):p.same_controls(left,right)
if __name__=="__main__":unittest.main()
