"""Checks for ties, empty truth and retention of unfavorable predictions."""
import unittest
from fixed_math import duels,comparison,observed,extract,cm
def grid(a,b):
    return dict(domain="forest",parent="u",side=256,pos=a[0]+a[2],masks={"agent":a,"tiny":b,**{k:b for k in cm.BASE}})
class TestFixed(unittest.TestCase):
    def test_unfavorable(self):
        low=(1,10,4,65521);high=(5,0,0,65531)
        obj=duels({"a":grid(low,high),"b":grid(high,low),"c":grid(low,low)},"agent")
        self.assertEqual((obj["wins"],obj["ties"],obj["losses"]),(1,1,1))
        self.assertEqual(obj["examples"]["tiny"][0]["id"],"a")
    def test_empty(self):
        z=(0,0,0,65536);err=(0,2,0,65534)
        obj=duels({"a":grid(z,err),"b":grid(z,z)},"agent")
        self.assertEqual(obj["positive"],0)
        self.assertEqual(obj["negative"],dict(empty=2,agent_false=0,tiny_false=1,agent_pixels=0,tiny_pixels=2))
    def test_grid(self):
        self.assertEqual(extract(observed((0,2,5,6))),(0,2,5,6))
        for s in ("0/1/2","1/1/2/-3","0,1,2,3"):
            with self.assertRaises(ValueError):extract(s)
    def test_missing(self):
        ok=(1,0,0,65535);bad=(0,3,1,65532)
        x=grid(ok,bad);y=grid(ok,bad);del y["masks"]["agent"]
        rows={"1":x,"2":y}
        self.assertEqual(comparison(rows,"agent")["n"],1)
        self.assertEqual(comparison(rows,"agent",lower=True)["n"],2)
        self.assertLess(comparison(rows,"agent",lower=True)["a"]["macro"],.001)
        self.assertNotIn("agent",y["masks"])
    def test_cluster(self):
        x=grid((1,0,0,65535),(0,3,1,65532))
        out=comparison({"a":x,"b":x},"agent",23)
        self.assertEqual(out["units"],{"forest":1})
        self.assertEqual(out["ci"],dict(low=1,high=1,included=23))
if __name__=="__main__":unittest.main()
