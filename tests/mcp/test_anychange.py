"""T18 contracts with explicit fake predictions; real SAM runs are separate evidence."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from algorithms.anychange.inference import prepare_inputs,run_manifest
from algorithms.anychange.backend import AnyChangeBackend
from scripts.make_anychange_fixture import create_fixture


class ExplicitMockBackend:
    """Overlapping artificial masks to exercise file and request handling only."""
    def __init__(self,empty=False):
        self.empty=empty
        self.calls=[]

    def predict(self,before,after,policy,point):
        self.calls.append({'before':before.copy(),'after':after.copy(),
                           'policy':dict(policy),'point':None if point is None else dict(point)})
        if self.empty:
            return {'masks':np.empty((0,256,256),bool),'scores':np.empty((0,),np.float32),'boxes':np.empty((0,4),np.float32)}
        masks=np.zeros((2,256,256),bool)
        masks[0,10:20,10:20]=True
        masks[1,15:25,15:25]=True
        return {'masks':masks,'scores':np.array([-.6,.2],np.float32),
                'boxes':np.array([[10,10,19,19],[15,15,24,24]],np.float32)}

    def provenance(self):
        return {'algorithm':'explicit_mock_not_real_anychange','real_model_executed':False,'device':'cpu'}


class NativeCallFake:
    """Pretend native object to verify backend prompt forwarding/cache lifecycle."""
    def __init__(self,usable_query=True):
        self.clear_count=0
        self.points=[]
        self.hyperparameters=[]
        self.usable_query=usable_query
        self.mask=np.zeros((256,256),bool)
        self.mask[80:84,90:95]=True
    def clear_cached_embedding(self):self.clear_count+=1
    def make_mask_generator(self,**kwargs):self.generator=kwargs
    def set_hyperparameters(self,**kwargs):self.hyperparameters.append(kwargs)
    def __call__(self,before,after):
        return {'masks':[self.mask],'scores':np.array([-.3],np.float32),'boxes':np.array([[90,80,94,83]],np.float32)}
    def single_point_q_mask(self,xy,image):
        self.points.append(('query',list(xy)))
        return self.mask if self.usable_query else np.zeros_like(self.mask)
    def single_point_match(self,xy,temporal,before,after):
        self.points.append(('match',list(xy),temporal))
        return {'rles':[self.mask],'change_confidence':np.array([-.3],np.float32),'boxes':np.array([[90,80,94,83]],np.float32)}


class AnyChangeContracts(unittest.TestCase):
    def setUp(self):
        base=ROOT/'work/mcp-temp';base.mkdir(parents=True,exist_ok=True)
        temporary=tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(temporary.cleanup)
        self.directory=Path(temporary.name)
        self.manifest=create_fixture(self.directory/'fixture')
        self.point_manifest=self.manifest.parent/'point_manifest.json'
        self.out=self.directory/'outputs'

    def edit(self,callback,point=False):
        path=self.point_manifest if point else self.manifest
        value=json.loads(path.read_text(encoding='utf-8'));callback(value)
        path.write_text(json.dumps(value),encoding='utf-8')

    def policy(self,callback=None):
        path=self.manifest.parent/'policy.json';value=json.loads(path.read_text())
        if callback:
            callback(value);path.write_text(json.dumps(value),encoding='utf-8')
        return value

    def rewrite_image(self,name,values,dtype):
        path=self.manifest.parent/name
        with rasterio.open(path) as source:profile=source.profile.copy()
        profile.update(dtype=dtype,count=values.shape[0],nodata=None)
        with rasterio.open(path,'w',**profile) as target:target.write(values.astype(dtype))

    def test_prepared_inputs_are_original_hwc_rgb_and_point_coordinates(self):
        auto=prepare_inputs(str(self.manifest))
        point=prepare_inputs(str(self.point_manifest),query=True)
        self.assertEqual(auto['before'].shape,(256,256,3));self.assertEqual(auto['before'].dtype,np.uint8)
        self.assertEqual(auto['after'].shape,(256,256,3));self.assertIsNone(auto['point'])
        self.assertEqual(point['point'],{'x':172,'y':132,'temporal':'after','coordinate_system':'pixel_xy_zero_based'})
        self.assertTrue(auto['before'].flags.c_contiguous)

    def test_optical_rgb_unit_metadata_is_mandatory(self):
        original=json.loads(self.manifest.read_text())
        for field,value in [('sensor_type','sar'),('band_order',['B','G','R']),('unit','reflectance')]:
            with self.subTest(field=field):
                self.manifest.write_text(json.dumps(original))
                self.edit(lambda m:m['before'].update({field:value}))
                with self.assertRaisesRegex(ValueError,'optical RGB'):prepare_inputs(str(self.manifest))

    def test_float_rgb_or_non_rgb_band_count_rejected(self):
        for count,dtype in [(3,'float32'),(4,'uint8')]:
            with self.subTest(count=count,dtype=dtype):
                self.rewrite_image('before.tif',np.ones((count,256,256)),dtype)
                with self.assertRaisesRegex(ValueError,'3-channel uint8 RGB'):prepare_inputs(str(self.manifest))

    def test_nodata_is_rejected_without_silent_fill(self):
        with rasterio.open(self.manifest.parent/'before.tif','r+') as d:
            values=d.read();values[:,1,1]=0;d.write(values);d.nodata=0
        with self.assertRaisesRegex(ValueError,'NoData'):prepare_inputs(str(self.manifest))

    def test_partial_or_nonbinary_quality_is_rejected(self):
        for invalid in [0,2]:
            with self.subTest(value=invalid):
                with rasterio.open(self.manifest.parent/'before_valid.tif','r+') as d:
                    qa=np.ones((256,256),np.uint8);qa[1,1]=invalid;d.write(qa,1)
                with self.assertRaisesRegex(ValueError,'fully valid'):prepare_inputs(str(self.manifest))

    def test_missing_quality_rejected(self):
        self.edit(lambda m:m['after'].pop('valid_mask'))
        with self.assertRaises(ValueError):prepare_inputs(str(self.manifest))

    def test_shifted_or_different_crs_grid_rejected(self):
        path=self.manifest.parent/'after.tif'
        with rasterio.open(path,'r+') as d:d.transform=from_origin(500001,3200000,1,1)
        with self.assertRaisesRegex(ValueError,'grids differ'):prepare_inputs(str(self.manifest))
        with rasterio.open(path,'r+') as d:
            d.transform=from_origin(500000,3200000,1,1);d.crs='EPSG:32649'
        with self.assertRaisesRegex(ValueError,'grids differ'):prepare_inputs(str(self.manifest))

    def test_reversed_dates_rejected(self):
        self.edit(lambda m:m['after'].update(date='2021-01-01'))
        with self.assertRaisesRegex(ValueError,'precede'):prepare_inputs(str(self.manifest))

    def test_query_requires_explicit_point(self):
        with self.assertRaisesRegex(ValueError,'Point requires'):prepare_inputs(str(self.manifest),query=True)

    def test_point_bounds_boolean_and_nonfinite_values_rejected(self):
        original=json.loads(self.point_manifest.read_text())
        for coordinate in ['x','y']:
            for value in [-1,256,True,float('nan'),float('inf')]:
                with self.subTest(coordinate=coordinate,value=value):
                    self.point_manifest.write_text(json.dumps(original))
                    self.edit(lambda m:m['point'].update({coordinate:value}),point=True)
                    with self.assertRaisesRegex(ValueError,'Point coordinate'):prepare_inputs(str(self.point_manifest),query=True)

    def test_point_temporal_identity_and_coordinate_system_required(self):
        original=json.loads(self.point_manifest.read_text())
        for update in [{'temporal':'unknown'},{'coordinate_system':'map_xy'},{'row':132}]:
            with self.subTest(update=update):
                self.point_manifest.write_text(json.dumps(original))
                self.edit(lambda m:m['point'].update(update),point=True)
                with self.assertRaisesRegex(ValueError,'Point requires'):prepare_inputs(str(self.point_manifest),query=True)

    def test_automatic_mode_never_ignores_point(self):
        with self.assertRaisesRegex(ValueError,'never silently ignores'):prepare_inputs(str(self.point_manifest))

    def test_prompt_grid_and_batch_resource_limits(self):
        original=self.policy()
        for field in ['points_per_side','points_per_batch']:
            for value in [0,17,True,1.5]:
                with self.subTest(field=field,value=value):
                    self.policy(lambda p:(p.clear(),p.update(original),p.update({field:value})))
                    with self.assertRaisesRegex(ValueError,'Resource-limited'):prepare_inputs(str(self.manifest))

    def test_matching_thresholds_use_finite_degree_bounds(self):
        original=self.policy()
        for field in ['change_confidence_threshold_degrees','object_similarity_threshold_degrees']:
            for value in [-1,181,True,float('nan')]:
                with self.subTest(field=field,value=value):
                    self.policy(lambda p:(p.clear(),p.update(original),p.update({field:value})))
                    with self.assertRaisesRegex(ValueError,'degrees'):prepare_inputs(str(self.manifest))

    def test_sam_filter_parameter_bounds(self):
        original=self.policy()
        for field,value in [('pred_iou_thresh',2),('stability_score_thresh',0),('box_nms_thresh',float('inf')),('area_thresh',True)]:
            with self.subTest(field=field):
                self.policy(lambda p:(p.clear(),p.update(original),p.update({field:value})))
                with self.assertRaisesRegex(ValueError,'finite in'):prepare_inputs(str(self.manifest))

    def test_policy_name_method_and_calibration_claim(self):
        original=self.policy()
        for update in [{'profile_id':'  '},{'method':'other_algorithm'},{'calibration_status':'validated'}]:
            with self.subTest(update=update):
                self.policy(lambda p:(p.clear(),p.update(original),p.update(update)))
                with self.assertRaisesRegex(ValueError,'experimental'):prepare_inputs(str(self.manifest))

    def test_absolute_manifest_and_output_required(self):
        with self.assertRaisesRegex(ValueError,'absolute'):prepare_inputs('analysis_manifest.json')
        with self.assertRaisesRegex(ValueError,'absolute'):run_manifest(str(self.manifest),'relative-output')

    def test_mock_overlapping_masks_union_artifacts_and_unchanged_inputs(self):
        hashes={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.manifest.parent.iterdir() if p.is_file()}
        fake=ExplicitMockBackend()
        with patch('algorithms.anychange.inference.backend.get_backend',return_value=fake):
            first=run_manifest(str(self.manifest),str(self.out));second=run_manifest(str(self.manifest),str(self.out))
        self.assertEqual(first['diagnostics']['candidate_count'],2)
        self.assertEqual(first['diagnostics']['candidate_pixels'],175)
        self.assertNotEqual(first['run_id'],second['run_id'])
        paths={a['kind']:Path(a['path']) for a in first['artifacts']}
        self.assertFalse(set(paths.values())&{Path(a['path']) for a in second['artifacts']})
        with np.load(paths['candidate_masks'],allow_pickle=False) as data:
            self.assertEqual(data['masks'].dtype,bool);self.assertEqual(data['masks'].shape,(2,256,256))
            self.assertEqual(int((data['masks'][0]&data['masks'][1]).sum()),25)
        with rasterio.open(self.manifest.parent/'before.tif') as src,rasterio.open(paths['mask_label']) as d:
            self.assertEqual(d.crs,src.crs);self.assertEqual(d.transform,src.transform);self.assertEqual(d.nodata,255)
            self.assertEqual(set(np.unique(d.read(1))),{0,1});self.assertEqual(int(d.read(1).sum()),175)
        candidates=json.loads(paths['candidate_metadata'].read_text())
        self.assertEqual(candidates['score_kind'],'negative_cosine_similarity')
        self.assertFalse(candidates['scores_are_calibrated_probability'])
        self.assertAlmostEqual(candidates['candidates'][0]['matching_score'],-.6,places=6)
        self.assertEqual(candidates['candidates'][0]['area_pixels'],100)
        self.assertFalse(first['diagnostics']['semantic_classification'])
        self.assertFalse(first['provenance']['real_model_executed'])
        for item in candidates['candidates']:self.assertNotIn('semantic_class',item)
        self.assertEqual(hashes,{p:hashlib.sha256(p.read_bytes()).hexdigest() for p in hashes})

    def test_empty_candidate_set_is_safe_npz_and_zero_union(self):
        with patch('algorithms.anychange.inference.backend.get_backend',return_value=ExplicitMockBackend(empty=True)):
            result=run_manifest(str(self.manifest),str(self.out))
        self.assertEqual(result['diagnostics']['candidate_count'],0);self.assertEqual(result['diagnostics']['candidate_pixels'],0)
        paths={a['kind']:a['path'] for a in result['artifacts']}
        with np.load(paths['candidate_masks'],allow_pickle=False) as archive:self.assertEqual(archive['masks'].shape,(0,256,256))
        self.assertEqual(json.loads(Path(paths['candidate_metadata']).read_text())['candidates'],[])
        with rasterio.open(paths['mask_label']) as d:self.assertFalse(d.read(1).any())

    def test_cached_backend_receives_original_point_then_no_stale_point(self):
        fake=ExplicitMockBackend()
        with patch('algorithms.anychange.inference.backend.get_backend',return_value=fake):
            run_manifest(str(self.manifest),str(self.out))
            query=run_manifest(str(self.point_manifest),str(self.out),query=True)
            run_manifest(str(self.manifest),str(self.out))
        self.assertEqual([c['point'] is None for c in fake.calls],[True,False,True])
        self.assertEqual(fake.calls[1]['point']['x'],172);self.assertEqual(fake.calls[1]['point']['y'],132)
        self.assertEqual(fake.calls[1]['point']['temporal'],'after')
        self.assertEqual(query['diagnostics']['mode'],'single_point')
        self.assertEqual(fake.calls[1]['before'].shape,(256,256,3))

    def test_invalid_backend_candidates_rejected_before_output_creation(self):
        image=np.zeros((256,256,3),np.uint8)
        base=ExplicitMockBackend().predict(image,image,{},None)
        cases=[{'masks':base['masks'].astype(np.uint8)},
               {'scores':np.array([float('nan'),0])},
               {'scores':np.array([2,0])},
               {'boxes':np.full((2,4),float('inf'))}]
        for update in cases:
            with self.subTest(fields=list(update)):
                fake=ExplicitMockBackend();fake.predict=lambda *_,update=update:{**base,**update}
                with patch('algorithms.anychange.inference.backend.get_backend',return_value=fake):
                    with self.assertRaisesRegex(RuntimeError,'Invalid upstream'):run_manifest(str(self.manifest),str(self.out))
                self.assertFalse(self.out.exists())

    def test_input_rejection_precedes_loading_any_weights(self):
        self.edit(lambda m:m['before'].update(sensor_type='sar'))
        with patch('algorithms.anychange.inference.backend.get_backend') as factory:
            with self.assertRaises(ValueError):run_manifest(str(self.manifest),str(self.out))
        factory.assert_not_called();self.assertFalse(self.out.exists())

    def test_candidate_boxes_must_be_ordered_original_image_coordinates(self):
        image=np.zeros((256,256,3),np.uint8)
        base=ExplicitMockBackend().predict(image,image,{},None)
        for box in [[-1,10,19,19],[10,10,256,19],[20,10,10,19],[10,25,19,15]]:
            with self.subTest(box=box):
                boxes=base['boxes'].copy();boxes[0]=box
                fake=ExplicitMockBackend();fake.predict=lambda *_,boxes=boxes:{**base,'boxes':boxes}
                with patch('algorithms.anychange.inference.backend.get_backend',return_value=fake):
                    with self.assertRaises(RuntimeError):run_manifest(str(self.manifest),str(self.out))
                self.assertFalse(self.out.exists())

    def test_backend_native_prompt_forwarding_and_embedding_cleanup(self):
        import torch  # Load native extension before the temporary module-map patch.
        native=NativeCallFake();model=AnyChangeBackend.__new__(AnyChangeBackend);model.model=native
        image=np.ones((256,256,3),np.uint8)
        decoder=types.SimpleNamespace(rle_to_mask=lambda value:value)
        module='torchange.models.segment_any_change.segment_anything.utils.amg'
        with patch.dict(sys.modules,{module:decoder}):
            a=model.predict(image,image,self.policy(),None)
            p=model.predict(image,image,self.policy(),{'x':42.5,'y':75,'temporal':'before'})
        self.assertEqual(native.clear_count,4)
        self.assertEqual(native.points,[('query',[42.5,75]),('match',[42.5,75],1)])
        self.assertEqual(native.hyperparameters[0]['change_confidence_threshold'],145)
        self.assertEqual(native.hyperparameters[0]['object_sim_thresh'],60)
        self.assertEqual(a['masks'].shape,p['masks'].shape)
        self.assertEqual(native.generator['points_per_batch'],8)

    def test_backend_unusable_point_query_errors_and_clears_cache(self):
        import torch  # Load native extension before the temporary module-map patch.
        native=NativeCallFake(usable_query=False);model=AnyChangeBackend.__new__(AnyChangeBackend);model.model=native
        image=np.ones((256,256,3),np.uint8)
        decoder=types.SimpleNamespace(rle_to_mask=lambda value:value)
        module='torchange.models.segment_any_change.segment_anything.utils.amg'
        with patch.dict(sys.modules,{module:decoder}):
            with self.assertRaisesRegex(ValueError,'no usable point-query mask'):
                model.predict(image,image,self.policy(),{'x':172,'y':132,'temporal':'after'})
        self.assertEqual(native.clear_count,2)
        self.assertEqual(native.points,[('query',[172,132])])


if __name__=='__main__':unittest.main()
