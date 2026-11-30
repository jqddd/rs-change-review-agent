"""T18 optical/coordinate/point contracts and candidate-set artifact writer."""
from datetime import date
import json
from pathlib import Path
import time
from uuid import uuid4
import numpy as np
import rasterio
from . import backend


def _absolute(value,name):
    if not isinstance(value,str) or not value.strip() or not Path(value).is_absolute():raise ValueError(f'{name} must be an absolute local path')
    return Path(value).resolve()


def _file(value,base):
    if not isinstance(value,str) or not value.strip():raise ValueError('Missing local file reference')
    p=Path(value);p=p if p.is_absolute() else base/p;p=p.resolve()
    if not p.is_file():raise ValueError(f'Input file missing: {p}')
    return p


def _json(path):
    if path.stat().st_size>2_000_000:raise ValueError('Manifest/policy JSON exceeds 2MB limit')
    value=json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value,dict):raise ValueError('JSON object required')
    return value


def _read(path,reference=None,rgb=False):
    with rasterio.open(path) as d:
        if d.driver!='GTiff' or d.crs is None or (d.width,d.height)!=(256,256) or not np.isfinite(tuple(d.transform)).all() or d.transform.determinant==0:
            raise ValueError('T18 requires aligned georeferenced 256x256 GeoTIFFs; no resizing, screenshots or missing coordinates')
        grid={'width':d.width,'height':d.height,'crs':d.crs,'transform':d.transform}
        if reference is not None and (d.crs!=reference['crs'] or not np.allclose(tuple(d.transform),tuple(reference['transform']),rtol=0,atol=1e-9)):
            raise ValueError('Input grids differ; register images before AnyChange')
        if (rgb and (d.count!=3 or any(dtype!='uint8' for dtype in d.dtypes))) or (not rgb and d.count!=1):
            raise ValueError('Optical image must be 3-channel uint8 RGB and valid_mask must be single-channel')
        values=d.read(masked=True)
        if np.ma.getmaskarray(values).any() or not np.isfinite(values.data).all():raise ValueError('First T18 version requires fully valid crops; NoData cannot be filled silently')
        if rgb:return np.ascontiguousarray(values.data.transpose(1,2,0)),grid
        if not np.isin(values,[0,1]).all() or not (values==1).all():raise ValueError('First T18 version requires fully valid binary quality masks; crop to an observed region')
        return np.asarray(values[0],bool),grid


def prepare_inputs(analysis_manifest,*,query=False):
    path=_absolute(analysis_manifest,'analysis_manifest')
    if not path.is_file():raise ValueError(f'analysis_manifest does not exist: {path}')
    m=_json(path);base=path.parent;inputs={path}
    if m.get('schema_version')!='0.1' or m.get('task')!='anychange_optical':raise ValueError('Expected schema_version0.1 task=anychange_optical')
    reference=None;result={};dates=[]
    for phase in ('before','after'):
        item=m.get(phase)
        if not isinstance(item,dict) or item.get('sensor_type')!='optical' or item.get('band_order')!=['R','G','B'] or item.get('unit')!='digital_number_0_255':
            raise ValueError('Only explicitly declared optical RGB digital numbers 0..255 are supported; SAR/hyperspectral are unsupported')
        try:dates.append(date.fromisoformat(item['date']))
        except (KeyError,TypeError,ValueError) as exc:raise ValueError('Explicit ISO dates are required') from exc
        image=_file(item.get('path'),base);quality=_file(item.get('valid_mask'),base);inputs.update([image,quality])
        values,grid=_read(image,reference,rgb=True);reference=reference or grid
        _read(quality,reference,rgb=False);result[phase]=values
    if not dates[0]<dates[1]:raise ValueError('before date must strictly precede after date')
    point=m.get('point')
    if query:
        if not isinstance(point,dict) or set(point)!={'x','y','temporal','coordinate_system'} or point.get('temporal') not in {'before','after'} or point.get('coordinate_system')!='pixel_xy_zero_based':
            raise ValueError('Point requires x,y,temporal before/after and coordinate_system=pixel_xy_zero_based')
        for key in ('x','y'):
            v=point[key]
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not np.isfinite(v) or not 0<=v<256:raise ValueError('Point coordinate must be finite and inside original 256x256 image, zero-based x=column,y=row')
    elif point is not None:raise ValueError('Use the point-query tool for a manifest with point; automatic mode never silently ignores a prompt')
    policy_path=_file(m.get('policy_path'),base);inputs.add(policy_path);policy=_json(policy_path)
    if (policy.get('method')!='official_anychange_v1_bitemporal_latent_matching' or policy.get('calibration_status')!='experimental'
            or not isinstance(policy.get('profile_id'),str) or not policy['profile_id'].strip()):raise ValueError('A named experimental AnyChange policy is required')
    for key in ('points_per_side','points_per_batch'):
        v=policy.get(key)
        if isinstance(v,bool) or not isinstance(v,int) or not 1<=v<=16:raise ValueError('Resource-limited points_per_side/points_per_batch must be integers in [1,16]')
    for key in ('pred_iou_thresh','stability_score_thresh','box_nms_thresh','area_thresh'):
        v=policy.get(key)
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not np.isfinite(v) or not 0<v<=1:raise ValueError(f'{key} must be finite in (0,1]')
    for key in ('change_confidence_threshold_degrees','object_similarity_threshold_degrees'):
        v=policy.get(key)
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not np.isfinite(v) or not 0<=v<=180:raise ValueError(f'{key} must be degrees in [0,180], not a confidence probability')
    return {**result,'grid':reference,'point':point,'policy':policy,'policy_path':policy_path,'input_paths':sorted(inputs),'manifest':m}


def run_manifest(analysis_manifest,output_dir,*,query=False):
    started=time.perf_counter();output=_absolute(output_dir,'output_dir')
    if output.exists() and not output.is_dir():raise ValueError('output_dir must be a directory')
    data=prepare_inputs(analysis_manifest,query=query);model=backend.get_backend()
    prediction=model.predict(data['before'],data['after'],data['policy'],data['point'])
    masks=prediction['masks'];scores=prediction['scores'];boxes=prediction['boxes']
    if (not isinstance(masks,np.ndarray) or masks.dtype!=bool or masks.ndim!=3 or masks.shape[1:]!=(256,256) or masks.shape[0]>1000
            or np.shape(scores)!=(len(masks),) or np.shape(boxes)!=(len(masks),4) or not np.isfinite(scores).all() or not np.isfinite(boxes).all()
            or np.any((scores < -1.00001)|(scores > 1.00001))):raise RuntimeError('Invalid upstream candidate masks/scores/boxes')
    if (np.any((boxes<0)|(boxes>=256)) or np.any(boxes[:,0]>boxes[:,2]) or np.any(boxes[:,1]>boxes[:,3])):
        raise RuntimeError('Upstream candidate boxes must be ordered xyxy coordinates within the original image')
    union=masks.any(axis=0) if len(masks) else np.zeros((256,256),bool)
    run_id='anychange_'+uuid4().hex;directory=output/run_id;directory.mkdir(parents=True,exist_ok=False);artifacts=[]
    for kind,values,nodata,taxonomy in [
        ('mask_label',union.astype(np.uint8),255,{'0':'no_selected_candidate','1':'class_agnostic_change_candidate','255':'invalid'}),
        ('valid_mask',np.ones((256,256),np.uint8),None,{'0':'invalid','1':'valid'})]:
        path=directory/(kind+'.tif')
        with rasterio.open(path,'w',driver='GTiff',**data['grid'],count=1,dtype='uint8',nodata=nodata,compress='deflate') as target:target.write(values,1)
        artifacts.append({'kind':kind,'path':str(path),'encoding':'uint8','nodata':nodata,'labels':taxonomy,'shape':[256,256],
            'crs':data['grid']['crs'].to_string(),'transform':list(data['grid']['transform'])[:6]})
    masks_path=directory/'candidate_masks.npz';np.savez_compressed(masks_path,masks=masks)
    artifacts.append({'kind':'candidate_masks','path':str(masks_path),'format':'NPZ boolean NxHxW; allow_pickle=False','candidate_count':len(masks),'overlap_allowed':True})
    metadata_path=directory/'candidates.json'
    candidates={'coordinate_system':'original_image_pixel_xy_zero_based','box_encoding':'upstream xyxy pixel coordinates',
        'score_kind':'negative_cosine_similarity','scores_are_calibrated_probability':False,'candidate_count':len(masks),
        'point':data['point'],'candidates':[{'candidate_id':i,'mask_index':i,'box_xyxy':boxes[i].astype(float).tolist(),
            'matching_score':float(scores[i]),'area_pixels':int(mask.sum())} for i,mask in enumerate(masks)]}
    metadata_path.write_text(json.dumps(candidates,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    artifacts.append({'kind':'candidate_metadata','path':str(metadata_path)})
    record_path=directory/'result.json';artifacts.append({'kind':'run_record','path':str(record_path)})
    result={'schema_version':'0.1','run_id':run_id,'summary':f'{len(masks)} class-agnostic candidate masks in '+('single-point' if query else 'automatic')+' mode; no semantic class or correctness-probability claim.',
        'artifacts':artifacts,'diagnostics':{'mode':'single_point' if query else 'automatic','candidate_count':len(masks),
            'candidate_pixels':int(union.sum()),'valid_pixels':256*256,'invalid_pixels':0,'point':data['point'],
            'point_original_coordinates_preserved':True,'matching_score_kind':'negative_cosine_similarity',
            'calibrated_confidence':False,'policy':data['policy'],'policy_sha256':backend.sha256(data['policy_path']),
            'internal_sam_encoder_size':[1024,1024],'original_input_size':[256,256],'semantic_classification':False},
        'warnings':['Candidate masks can overlap; candidate_count is not a count of real-world objects.',
            'Matching scores are not calibrated probabilities; outputs do not confirm building, forest, cause or damage semantics.',
            'Only aligned fully valid optical RGB crops are supported. No automatic georegistration, resampling or missing-data repair.',
            'The resource-limited prompt grid and thresholds are experimental, not the paper evaluation protocol. Empty output is not proof of no real change.'],
        'elapsed_seconds':time.perf_counter()-started,'provenance':{**model.provenance(),'source':data['manifest'].get('source',{'kind':'unspecified'}),
            'inputs':[{'path':str(p),'sha256':backend.sha256(p)} for p in data['input_paths']]}}
    record_path.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    return result
