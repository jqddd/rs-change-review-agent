"""T11 georeferenced input contract, validity, object damage voting and artifacts."""
from __future__ import annotations
from datetime import date
import json
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
import rasterio
from . import backend

DAMAGE_LABELS={'0':'background','1':'no_damage','2':'minor_damage','3':'major_damage','4':'destroyed','255':'invalid'}


def _absolute(value,name):
    if not isinstance(value,str) or not value.strip() or not Path(value).is_absolute():
        raise ValueError(f'{name} must be an absolute local path')
    return Path(value).resolve()


def _file(value,base):
    if not isinstance(value,str) or not value.strip():
        raise ValueError('A local input file reference is required')
    path=Path(value)
    path=(path if path.is_absolute() else base/path).resolve()
    if not path.is_file():
        raise ValueError(f'Input file does not exist: {path}')
    return path


def _json(path):
    if path.stat().st_size>2_000_000:
        raise ValueError('Manifest/policy JSON exceeds 2MB')
    value=json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value,dict):raise ValueError('Manifest/policy must be an object')
    return value


def _grid(ds,reference=None):
    if ds.driver!='GTiff' or ds.crs is None or (ds.width,ds.height)!=(1024,1024):
        raise ValueError('Requires georeferenced 1024x1024 GeoTIFF; PNG and automatic resizing are unsupported')
    if not np.isfinite(tuple(ds.transform)).all() or abs(ds.transform.determinant)==0:
        raise ValueError('Requires finite invertible affine transform')
    grid={'width':ds.width,'height':ds.height,'crs':ds.crs,'transform':ds.transform}
    if reference is not None and (grid['crs']!=reference['crs'] or not np.allclose(tuple(grid['transform']),tuple(reference['transform']),rtol=0,atol=1e-9)):
        raise ValueError('Input grids differ; registration/resampling must be prepared upstream')
    return grid


def prepare_inputs(analysis_manifest):
    path=_absolute(analysis_manifest,'analysis_manifest')
    if not path.is_file():raise ValueError(f'analysis_manifest file does not exist: {path}')
    manifest=_json(path)
    if manifest.get('schema_version')!='0.1' or manifest.get('task')!='building_damage_changeos':
        raise ValueError('Requires schema_version=0.1, task=building_damage_changeos')
    base=path.parent;inputs={path};grid=None
    valid=np.ones((1024,1024),bool);images={};dates=[]
    for phase in ('before','after'):
        item=manifest.get(phase)
        if not isinstance(item,dict) or item.get('band_order')!=['R','G','B'] or item.get('unit')!='digital_number_0_255':
            raise ValueError('Each observation requires band_order=[R,G,B], unit=digital_number_0_255')
        try:dates.append(date.fromisoformat(item['date']))
        except (KeyError,TypeError,ValueError) as exc:raise ValueError('Each observation needs an ISO date') from exc
        source=_file(item.get('path'),base);inputs.add(source)
        with rasterio.open(source) as ds:
            current=_grid(ds,grid);grid=grid or current
            if ds.count!=3 or ds.dtypes!=('uint8','uint8','uint8'):
                raise ValueError('Requires exactly three uint8 RGB channels, no scale conversion')
            if any(name in ('R','G','B','red','green','blue') for name in ds.descriptions):
                if list(ds.descriptions) not in (['R','G','B'],['red','green','blue']):
                    raise ValueError('Raster band metadata contradicts RGB order')
            image=ds.read(masked=True)
            valid &= ~np.ma.getmaskarray(image).any(axis=0)
            images[phase]=image.filled(0).astype(np.uint8)
        qa=_file(item.get('valid_mask'),base);inputs.add(qa)
        with rasterio.open(qa) as ds:
            _grid(ds,grid)
            if ds.count!=1:raise ValueError('valid_mask must be single-channel 0/1')
            quality=ds.read(1,masked=True)
            usable=~np.ma.getmaskarray(quality)
            if not np.isin(quality.data[usable],[0,1]).all():raise ValueError('valid_mask must contain only 0/1')
            valid &= usable & (quality.filled(0)==1)
    try:event=date.fromisoformat(manifest['event_date'])
    except (KeyError,TypeError,ValueError) as exc:raise ValueError('event_date must be an ISO date') from exc
    if not dates[0]<event<=dates[1]:raise ValueError('Dates must satisfy before < event_date <= after')
    if not valid.any():raise ValueError('No valid pixels after joint quality/NoData masks')
    policy_path=_file(manifest.get('policy_path'),base);inputs.add(policy_path)
    policy=_json(policy_path)
    if (not isinstance(policy.get('profile_id'),str) or not policy['profile_id'].strip()
            or policy.get('method')!='official_changeos_object_vote'
            or policy.get('localization_logit_threshold')!=0
            or policy.get('damage_class_weights')!=[8.,38.,25.,11.]
            or policy.get('connectivity')!=8 or policy.get('calibration_status')!='unvalidated_local_scene'):
        raise ValueError('Requires named unchanged author object-vote policy; local scene calibration unvalidated')
    # Fill joint invalid pixels with a neutral pixel-space value before normalize.
    # Output invalidity is retained; receptive-field influence remains possible.
    for image in images.values():image[:,~valid]=0
    return {**images,'valid':valid,'grid':grid,'manifest':manifest,'policy':policy,
            'policy_path':policy_path,'input_paths':sorted(inputs)}


def run_manifest(analysis_manifest,output_dir):
    started=time.perf_counter();output=_absolute(output_dir,'output_dir')
    if output.exists() and not output.is_dir():raise ValueError('output_dir must be a directory')
    prepared=prepare_inputs(analysis_manifest)
    model=backend.get_backend();prediction=model.predict(prepared['before'],prepared['after'])
    valid=prepared['valid']
    loc=np.asarray(prediction['building']);damage=np.asarray(prediction['pixel_damage'])
    if loc.shape!=valid.shape or damage.shape!=valid.shape or not np.isin(loc,[0,1]).all() or not np.isin(damage,[0,1,2,3,4]).all():
        raise RuntimeError('Backend must return HxW binary building and damage labels 0..4')
    loc=loc.astype(bool)&valid
    pixel_damage=np.where(valid,damage,0).astype(np.uint8)
    refined=backend.object_vote(loc,pixel_damage)
    building=np.where(valid,loc,255).astype(np.uint8)
    damage_out=np.where(valid,refined,255).astype(np.uint8)
    run_id='changeos_'+uuid4().hex;directory=output/run_id;directory.mkdir(parents=True,exist_ok=False)
    artifacts=[]
    for kind,array,nodata,labels in [('building_mask',building,255,{'0':'background','1':'building','255':'invalid'}),
            ('damage_class',damage_out,255,DAMAGE_LABELS),('valid_mask',valid.astype(np.uint8),None,{'0':'invalid','1':'valid'})]:
        path=directory/(kind+'.tif')
        with rasterio.open(path,'w',driver='GTiff',**prepared['grid'],count=1,dtype='uint8',nodata=nodata,compress='deflate') as ds:ds.write(array,1)
        artifacts.append({'kind':kind,'path':str(path),'encoding':'uint8','nodata':nodata,'shape':list(valid.shape),
            'crs':prepared['grid']['crs'].to_string(),'transform':list(prepared['grid']['transform'])[:6],'labels':labels})
    result_path=directory/'result.json';artifacts.append({'kind':'run_record','path':str(result_path)})
    counts={DAMAGE_LABELS[str(cls)]:int((damage_out==cls).sum()) for cls in range(1,5)}
    result={'schema_version':'0.1','run_id':run_id,'summary':f"Building localization and object-voted damage labels saved; {int(loc.sum())} localized building pixels. Scene accuracy unvalidated.",
        'artifacts':artifacts,'diagnostics':{'building_pixels':int(loc.sum()),'damage_pixels':counts,
            'valid_pixels':int(valid.sum()),'invalid_pixels':int((~valid).sum()),'policy':prepared['policy'],
            'policy_sha256':backend.sha256(prepared['policy_path']),'object_voting':'8-connected author weighted vote; invalid excluded before components',
            'threshold_calibrated_for_scene':False,'grid_alignment':'metadata only, not an estimated registration'},
        'warnings':['Real task weights; no independent disaster event accuracy validated.',
            'Object-voted damage classes are categorical outputs, not calibrated probabilities.',
            'Invalid RGB inputs are filled with 0 before normalization and removed before component voting; CNN receptive fields may affect adjacent valid pixels.',
            'Building localization is not a building-change Mask or instance count. No automatic tiling/registration/quality detection.'],
        'elapsed_seconds':time.perf_counter()-started,
        'provenance':{**model.provenance(),'source':prepared['manifest'].get('source',{'kind':'unspecified'}),
            'inputs':[{'path':str(path),'sha256':backend.sha256(path)} for path in prepared['input_paths']]}}
    result_path.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return result
