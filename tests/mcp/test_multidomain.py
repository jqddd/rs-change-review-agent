"""Analytical invariants and input rejection, separate from scene accuracy."""
import json
from pathlib import Path
import sys,tempfile,unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from algorithms.irmad.inference import irmad
from algorithms.c2c.inference import distances
from algorithms.multidomain_common import finite,integer

class ClassicalInvariants(unittest.TestCase):
    def test_irmad_invariant_to_invertible_affine_radiometry(self):
        rng=np.random.default_rng(123);x=rng.normal(size=(1500,4));transform=np.array([[1,.1,0,0],[0,2,.2,0],[0,0,.7,.1],[.2,0,0,1.2]])
        y=x@transform+np.array([.1,-.2,.3,.4]);r=irmad(x,y)
        self.assertLess(float(r['chi_square'].max()),1e-10)
        self.assertTrue(r['converged'])
    def test_irmad_local_change_exceeds_unchanged_scores(self):
        rng=np.random.default_rng(12);x=rng.normal(size=(2000,4));y=x+rng.normal(scale=.03,size=x.shape);y[:100]+=3
        r=irmad(x,y)
        self.assertGreater(float(np.median(r['chi_square'][:100])),100)
        self.assertGreater(float(np.median(r['chi_square'][:100])),20*float(np.median(r['chi_square'][100:])))
    def test_irmad_refuses_redundant_bands_and_invalid_samples(self):
        x=np.ones((100,3))
        with self.assertRaisesRegex(ValueError,'covariance'):irmad(x,x)
        with self.assertRaises(ValueError):irmad(x[:10],x[:10])
        x=np.random.default_rng(1).normal(size=(100,3));x[0,0]=np.nan
        with self.assertRaises(ValueError):irmad(x,x)
    def test_c2c_matches_brute_force_including_source_indices(self):
        rng=np.random.default_rng(1);a=rng.normal(size=(30,3));b=rng.normal(size=(23,3));d,i=distances(a,b)
        brute=np.linalg.norm(b[:,None]-a[None],axis=-1)
        np.testing.assert_allclose(d,brute.min(1),atol=1e-12);np.testing.assert_array_equal(i,brute.argmin(1))
    def test_c2c_is_directed_and_unsigned(self):
        a=np.array([[0.,0,0],[10,0,0]]);b=a[:1]
        d,_=distances(a,b);reverse,_=distances(b,a)
        np.testing.assert_array_equal(d,[0]);np.testing.assert_array_equal(reverse,[0,10])
    def test_numeric_policy_rejects_bool_nan_and_out_of_bounds(self):
        for value in (True,float('nan'),-1):
            with self.assertRaises(ValueError):finite(value,'threshold',0,1)
        with self.assertRaises(ValueError):integer(True,'iterations',1,100)

class TaskContracts(unittest.TestCase):
    def setUp(self):
        (ROOT/'work/mcp-temp').mkdir(parents=True,exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'work/mcp-temp');self.addCleanup(self.tmp.cleanup);self.base=Path(self.tmp.name)
    def write(self,obj):
        p=self.base/'manifest.json';p.write_text(json.dumps(obj));return str(p)
    def test_floodvit_requires_three_sar_acquisitions(self):
        from algorithms.floodvit.inference import prepare_inputs
        with self.assertRaisesRegex(ValueError,'Three dated'):prepare_inputs(self.write({'schema_version':'0.1','task':'floodvit_sar','aligned':True,'before':{},'after':{}}))
    def test_worldfloods_rejects_rgb_as_four_band_optical(self):
        from algorithms.worldfloods.inference import prepare_inputs
        m={'schema_version':'0.1','task':'worldfloods_water_pair','aligned':True,'before':{'date':'2020-01-01','sensor':'RGB'},'after':{'date':'2020-01-02'}}
        with self.assertRaisesRegex(ValueError,'Sentinel-2'):prepare_inputs(self.write(m))
    def test_bright_rejects_raw_sar_profile(self):
        from algorithms.changemamba_bright.inference import prepare_inputs
        m={'schema_version':'0.1','task':'changemamba_bright','aligned':True,'radiometric_profile':'sigma0','before':{'date':'2020-01-01'},'after':{'date':'2020-01-02'}}
        with self.assertRaisesRegex(ValueError,'BRIGHT_published_uint8'):prepare_inputs(self.write(m))
    def test_prithvi_rejects_generic_rgb(self):
        from algorithms.prithvi_burn.inference import prepare_inputs
        with self.assertRaisesRegex(ValueError,'HLS'):prepare_inputs(self.write({'schema_version':'0.1','task':'prithvi_burn_scars','observation':{'date':'2020-01-01','sensor':'RGB'}}))
    def test_landslide_rejects_generic_s2_without_benchmark_preparation(self):
        from algorithms.landslide4sense.inference import prepare_inputs
        with self.assertRaisesRegex(ValueError,'official|Official'):prepare_inputs(self.write({'schema_version':'0.1','task':'landslide4sense','data_profile':'raw_sentinel2'}))

if __name__=='__main__':unittest.main()
