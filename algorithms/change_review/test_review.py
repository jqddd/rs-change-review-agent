import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from review import agreement, propose, read_mask, run


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.m = np.zeros((12,12), dtype=bool)
        self.m[2:9,2:9] = True
        self.m[4,4] = False
        self.m[10,10] = True
        self.v = np.ones_like(self.m)
        Image.fromarray(self.m.astype("uint8")).save(self.root/"m.png")
        self.req = dict(mask=dict(path="m.png",foreground=1),fully_valid=True,
                        methods=["sieve","fill_holes","remove_specks"],size=4)

    def execute(self):
        out=run(self.req,self.root,self.root/"runs")
        return json.loads((out/"report.json").read_text()),out

    def test_candidates(self):
        for method, added, removed in [("sieve",1,1),("fill_holes",1,0),("remove_specks",0,1)]:
            with self.subTest(method=method):
                c=propose(method,self.m,self.v,4,8)
                self.assertEqual((int((c & ~self.m).sum()),int((self.m & ~c).sum())),(added,removed))

    def test_connectivity_threshold(self):
        a=np.eye(4,dtype=bool)
        for conn,expected in [(4,0),(8,4)]:
            self.assertEqual(int(propose("remove_specks",a,np.ones_like(a),4,conn).sum()),expected)

    def test_invalid_boundary(self):
        self.v[4,4]=False
        self.v[10,10]=False
        for method in self.req["methods"]:
            c=propose(method,self.m,self.v,4,8)
            np.testing.assert_array_equal(c[~self.v],self.m[~self.v])

    def test_quality_and_immutability(self):
        original=(self.root/"m.png").read_bytes()
        self.req["reference"]=self.req["mask"]
        r,first=self.execute()
        self.assertEqual(r["candidates"]["sieve"]["quality"],"regressed")
        self.assertEqual(r["candidates"]["sieve"]["harmed"],2)
        self.assertFalse(r["applied"])
        self.assertNotEqual(first,self.execute()[1])
        self.assertEqual(original,(self.root/"m.png").read_bytes())

    def test_entropy_and_peer(self):
        self.req["peer"]=self.req["mask"]
        p=np.full(self.m.shape,0.5)
        p[0,0]=0
        p[0,1]=1
        np.save(self.root/"p.npy",p)
        self.req["probability"]="p.npy"
        r,out=self.execute()
        np.testing.assert_array_equal(np.load(out/"entropy_bits.npy")[0,:3],[0,0,1])
        self.assertEqual(r["peer_agreement"]["iou"],1)
        for item in r["regions"]:
            x,y=item["point_xy"]
            self.assertTrue(self.m[y,x])
            self.assertEqual(item["mean_disagreement"],0)
        self.assertEqual(r["candidates"]["sieve"]["quality"],"unverified")

    def test_bad_probability_atomic(self):
        for value in [np.nan,1.1,-0.1]:
            np.save(self.root/"p.npy",np.full(self.m.shape,value))
            self.req["probability"]="p.npy"
            with self.assertRaises(ValueError):
                self.execute()
        self.assertFalse(list((self.root/"runs").iterdir()))

    def test_invalid_masks(self):
        with self.assertRaises(ValueError):
            read_mask(self.root/"m.png",255)
        with self.assertRaises(ValueError):
            read_mask(self.root/"m.png",1,(10,10))
        self.req["fully_valid"]=False
        with self.assertRaises(ValueError):
            self.execute()

    def test_empty_iou(self):
        a=np.zeros((2,2),bool)
        self.assertIsNone(agreement(a,a,~a)["iou"])


if __name__=="__main__":
    unittest.main()
