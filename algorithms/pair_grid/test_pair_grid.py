import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import rasterio
from rasterio.transform import from_origin

from handoff import write_tile, infer
from pair_grid import inspect_pair, restore_mask, tile_pair


class PairTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)

    def png(self):
        a=np.random.default_rng(4).integers(0,256,(509,513,3),dtype=np.uint8)
        Image.fromarray(a).save(self.root/"a.png")
        return self.root/"a.png",a

    def test_roundtrip_and_edges(self):
        p,a=self.png()
        manifest=tile_pair(p,p,self.root/"tiles",pixel_aligned=True)
        m=json.loads(manifest.read_text())
        self.assertEqual((m["tiles"][-1]["w"],m["tiles"][-1]["h"]),(1,253))
        predictions=[]
        for t in m["tiles"]:
            with Image.open(manifest.parent/f"{t['id']}_A.png") as im:
                pred=(np.array(im)[:,:,0]>128).astype("uint8")
            dest=self.root/f"{t['id']}.png"
            write_tile(dest,pred,m["batch"],t["id"],"prediction")
            predictions.append((t["id"],dest))
        for invalid in (predictions[:-1],predictions+[predictions[0]]):
            with self.assertRaises(ValueError):
                restore_mask(manifest,invalid,self.root/"bad.tif")
        restore_mask(manifest,predictions[::-1],self.root/"out.tif")
        with rasterio.open(self.root/"out.tif") as ds:
            np.testing.assert_array_equal(ds.read(1),a[:,:,0]>128)
        self.assertEqual(m["valid_pixels"],513*509)

    def test_pixel_confirmation(self):
        p,_=self.png()
        with self.assertRaises(ValueError):
            tile_pair(p,p,self.root/"tiles")

    def test_handoff_and_swapped_batches(self):
        p,_=self.png()
        a=tile_pair(p,p,self.root/"a",pixel_aligned=True)
        b=tile_pair(p,p,self.root/"b",pixel_aligned=True)
        calls=[]
        def detect(before,after):
            calls.append(before)
            return np.zeros((256,256),dtype="uint8")
        preds=self.root/"preds"
        infer(a,preds,detect)
        self.assertEqual(len(calls),2)
        pairs=[(f.stem,f) for f in preds.glob("*.png")]
        with self.assertRaisesRegex(ValueError,"mismatch"):
            restore_mask(b,pairs,self.root/"wrong.tif")
        infer(b,self.root/"other",detect)
        mixed=[(key,self.root/"other"/f.name if key=="y0_x0" else f) for key,f in pairs]
        with self.assertRaisesRegex(ValueError,"mismatch"):
            restore_mask(a,mixed,self.root/"mixed.tif")
        self.assertFalse((self.root/"mixed.tif").exists())
        restore_mask(a,pairs,self.root/"ok.tif")
        with rasterio.open(self.root/"ok.tif") as ds:
            out=ds.read(1)
            self.assertTrue((out[:256,:512]==0).all())
            self.assertTrue((out[256:]==255).all())
            self.assertTrue((out[:,512:]==255).all())

    def test_partial_validity_skips_detector(self):
        path=self.root/"part.tif"
        with rasterio.open(path,"w",driver="GTiff",width=256,height=256,
                           count=3,dtype="uint8",nodata=255,crs="EPSG:32650",
                           transform=from_origin(500000,3300000,1,1)) as ds:
            data=np.zeros((3,256,256),dtype="uint8")
            data[0,1,1]=255
            ds.write(data)
        manifest=tile_pair(path,path,self.root/"tiles")
        infer(manifest,self.root/"pred",lambda *_: self.fail("Unexpected inference"))
        r=json.loads((self.root/"pred"/"coverage.json").read_text())
        self.assertEqual(r["tiles"][0]["reason"],"partial_validity")

    def test_shift_nodata_black(self):
        for name,offset in (("a",0),("b",1)):
            with rasterio.open(self.root/f"{name}.tif","w",driver="GTiff",width=5,height=4,
                               count=3,dtype="uint8",nodata=255,crs="EPSG:32650",
                               transform=from_origin(500000+offset,3300000,1,1)) as ds:
                arr=np.zeros((3,4,5),dtype="uint8")
                arr[0,0 if name=="a" else 1,2]=255
                ds.write(arr)
        a,b=self.root/"a.tif",self.root/"b.tif"
        self.assertFalse(inspect_pair(a,b)["same_grid_metadata"])
        m=tile_pair(a,b,self.root/"tiles",size=5)
        with Image.open(m.parent/"y0_x0_valid.png") as im:
            mask=np.asarray(im)
            expected=np.zeros((5,5),dtype="uint8")
            expected[:4,1:]=1
            expected[0,2]=expected[1,3]=0
            np.testing.assert_array_equal(mask,expected)
        pred=self.root/"prediction.png"
        write_tile(pred,mask,json.loads(m.read_text())["batch"],"y0_x0","prediction")
        restore_mask(m,[("y0_x0",pred)],self.root/"out.tif")
        with rasterio.open(self.root/"out.tif") as ds,rasterio.open(a) as ref:
            np.testing.assert_array_equal(ds.read(1),np.where(expected[:4],1,255))
            self.assertEqual((ds.crs,ds.transform),(ref.crs,ref.transform))


if __name__=="__main__":
    unittest.main()
