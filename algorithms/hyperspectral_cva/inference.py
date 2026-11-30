"""Untrained hyperspectral CVA with explicit good-band, unit and threshold contracts.

The Euclidean change-vector and Otsu formulas are independently implemented,
with changedet as a primary reference. No semantic classes are inferred.
"""
from __future__ import annotations
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import time
from uuid import uuid4
import numpy as np
import rasterio

METHOD='hyperspectral_cva_l2_reflectance'
MAX_PIXELS=1_048_576
MAX_VALUES=16_777_216
FLOAT_NODATA=-9999.0


def sha256(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def absolute(value,name):
    if not isinstance(value,str) or not value.strip() or not Path(value).is_absolute():
        raise ValueError(f'{name} must be an absolute local path')
    return Path(value).resolve()


def local_file(value,base):
    if not isinstance(value,str) or not value.strip():raise ValueError('Missing local file reference')
    path=Path(value);path=(path if path.is_absolute() else base/path).resolve()
    if not path.is_file():raise ValueError(f'Local input file missing: {path}')
    return path


def load_json(path):
    if path.stat().st_size>2_000_000:raise ValueError('Manifest/policy JSON exceeds 2 MB')
    value=json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(value,dict):raise ValueError('Manifest/policy JSON must be an object')
    return value


def number(value,name,minimum=None,maximum=None):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be an explicit finite number')
    if minimum is not None and value<minimum or maximum is not None and value>maximum:
        raise ValueError(f'{name} outside supported policy bounds')
    return float(value)


def read_raster(path,band,reference=None):
    if isinstance(band,bool) or not isinstance(band,int) or band<1:raise ValueError('band must be a positive one-based integer')
    with rasterio.open(path) as d:
        if d.driver!='GTiff' or d.crs is None:raise ValueError('A georeferenced GeoTIFF is required; RGB screenshots unsupported')
        if d.width*d.height>MAX_PIXELS:raise ValueError('Image exceeds 1,048,576 pixels; prepare subsets first')
        if not np.isfinite(tuple(d.transform)).all() or abs(d.transform.determinant)==0:
            raise ValueError('Raster transform must be finite and invertible')
        grid={'width':d.width,'height':d.height,'crs':d.crs,'transform':d.transform}
        if reference is not None and (d.width!=reference['width'] or d.height!=reference['height'] or d.crs!=reference['crs'] or not np.allclose(tuple(d.transform),tuple(reference['transform']),rtol=0,atol=1e-9)):
            raise ValueError('Spectral/quality grids differ; no automatic registration or resampling')
        if band>d.count:raise ValueError('Requested raster band does not exist')
        raw=d.read(band,masked=True);values=raw.astype(np.float64).filled(np.nan)
        valid=~np.ma.getmaskarray(raw)&np.isfinite(values)
        description=d.descriptions[band-1]
    return values,valid,grid,description


def validate_policy(policy):
    if policy.get('schema_version')!='0.1' or policy.get('method')!=METHOD or policy.get('magnitude_unit')!='reflectance_l2':
        raise ValueError('Policy requires CVA L2 physical-reflectance method and magnitude_unit=reflectance_l2')
    if not isinstance(policy.get('profile_id'),str) or not policy['profile_id'].strip() or policy.get('calibration_status')!='experimental':
        raise ValueError('A named experimental policy is required')
    if policy.get('threshold_strategy') not in ('fixed','otsu'):raise ValueError('threshold_strategy must be fixed or otsu')
    number(policy.get('minimum_magnitude'),'minimum_magnitude',1e-9,100)
    if policy['threshold_strategy']=='fixed':number(policy.get('fixed_threshold'),'fixed_threshold',1e-9,100)
    else:
        bins=policy.get('otsu_bins');samples=policy.get('otsu_min_valid_pixels')
        if isinstance(bins,bool) or not isinstance(bins,int) or not 16<=bins<=4096:raise ValueError('otsu_bins must be integer16..4096')
        if isinstance(samples,bool) or not isinstance(samples,int) or not 2<=samples<=MAX_PIXELS:raise ValueError('otsu_min_valid_pixels must be integer2..maximum_pixels')
        number(policy.get('otsu_min_dynamic_range'),'otsu_min_dynamic_range',1e-9,100)
        if policy.get('degenerate_otsu_behavior')!='use_minimum_magnitude':raise ValueError('Degenerate Otsu fallback must be explicitly use_minimum_magnitude')


def otsu_threshold(values,bins=256):
    """Histogram between-class variance; None if no nonempty two-class split."""
    x=np.asarray(values,dtype=np.float64).ravel()
    if x.size<2 or not np.isfinite(x).all() or np.ptp(x)<=0:return None
    counts,edges=np.histogram(x,bins=bins,range=(float(x.min()),float(x.max())))
    centers=(edges[:-1]+edges[1:])/2;w=np.cumsum(counts,dtype=np.float64);w2=w[-1]-w
    moment=np.cumsum(counts*centers,dtype=np.float64);usable=(w>0)&(w2>0)
    score=np.full(bins,-np.inf)
    score[usable]=(moment[-1]*w[usable]-moment[usable]*w[-1])**2/(w[usable]*w2[usable])
    return None if not np.isfinite(score).any() else float(centers[int(np.argmax(score))])


def cva(before,after,valid,policy):
    validate_policy(policy)
    before=np.asarray(before,dtype=np.float64);after=np.asarray(after,dtype=np.float64)
    if before.ndim!=3 or after.shape!=before.shape or before.shape[0]<8:raise ValueError('CVA requires matched CHW cubes with at least eight retained bands')
    if np.asarray(valid).shape!=before.shape[1:]:raise ValueError('Validity must match HxW')
    valid=np.asarray(valid,bool)&np.isfinite(before).all(axis=0)&np.isfinite(after).all(axis=0)
    if not valid.any():raise ValueError('No jointly valid pixels remain')
    diff=after-before
    magnitude=np.sqrt(np.square(diff).sum(axis=0))
    samples=magnitude[valid];raw=None;reason=None;floor=float(policy['minimum_magnitude'])
    if policy['threshold_strategy']=='fixed':threshold=max(floor,float(policy['fixed_threshold']))
    else:
        if samples.size<policy['otsu_min_valid_pixels']:reason='insufficient_valid_samples'
        elif float(np.ptp(samples))<policy['otsu_min_dynamic_range']:reason='insufficient_dynamic_range'
        else:
            raw=otsu_threshold(samples,policy['otsu_bins'])
            if raw is None:reason='no_nonempty_otsu_split'
        threshold=floor if reason else max(floor,raw)
    mask=np.full(valid.shape,255,np.uint8);mask[valid]=(magnitude[valid]>threshold).astype(np.uint8)
    return {'difference':diff,'magnitude':magnitude,'mask':mask,'valid':valid,
        'threshold':{'strategy':policy['threshold_strategy'],'raw_otsu_threshold':raw,'minimum_magnitude':floor,
            'actual_threshold':threshold,'comparison':'strict_greater_than','degenerate_fallback_reason':reason,
            'valid_magnitude_range':[float(samples.min()),float(samples.max())]}}


def prepare_inputs(analysis_manifest):
    path=absolute(analysis_manifest,'analysis_manifest')
    if not path.is_file():raise ValueError(f'analysis_manifest does not exist: {path}')
    manifest=load_json(path);base=path.parent;inputs={path}
    if manifest.get('schema_version')!='0.1' or manifest.get('task')!='hyperspectral_cva':raise ValueError('Expected schema_version0.1 task=hyperspectral_cva')
    if manifest.get('normalization')!={'method':'physical_reflectance'}:
        raise ValueError('normalization must explicitly be physical_reflectance; no date-wise standardization')
    observations=[];dates=[]
    for phase in ('before','after'):
        obs=manifest.get(phase)
        if not isinstance(obs,dict) or obs.get('sensor_type')!='hyperspectral' or obs.get('processing_level')!='surface_reflectance':
            raise ValueError('Each date requires hyperspectral surface-reflectance metadata')
        for field in ('sensor','radiometric_harmonization_id'):
            if not isinstance(obs.get(field),str) or not obs[field].strip():raise ValueError(f'{phase}.{field} is required')
        try:dates.append(date.fromisoformat(obs['date']))
        except (KeyError,TypeError,ValueError) as exc:raise ValueError('Each date requires ISO date') from exc
        bands=obs.get('bands')
        if not isinstance(bands,list) or not 8<=len(bands)<=512:raise ValueError('Expected8..512 explicit hyperspectral bands, not RGB')
        identities=[];centers=[]
        for item in bands:
            if not isinstance(item,dict) or not isinstance(item.get('band_id'),str) or not item['band_id'].strip():raise ValueError('Each band requires band_id')
            identities.append(item['band_id']);centers.append(number(item.get('wavelength_nm'),'wavelength_nm',300,2600))
            number(item.get('fwhm_nm'),'fwhm_nm',1e-6,500)
            if item.get('unit')!='surface_reflectance' or not isinstance(item.get('good_band'),bool):raise ValueError('Each band requires unit=surface_reflectance and explicit bool good_band')
            if number(item.get('scale'),'scale')<=0:raise ValueError('Reflectance scale must be positive')
            number(item.get('offset'),'offset')
        if len(set(identities))!=len(identities) or np.any(np.diff(centers)<=0):raise ValueError('Band identities must be unique and wavelengths strictly increasing')
        observations.append(obs)
    if not dates[0]<dates[1]:raise ValueError('before date must strictly precede after date')
    before,after=observations
    if before['sensor']!=after['sensor'] or before['radiometric_harmonization_id']!=after['radiometric_harmonization_id']:
        raise ValueError('Sensor and radiometric harmonization protocol must match; spectral resampling/harmonization is upstream')
    if len(before['bands'])!=len(after['bands']):raise ValueError('Paired band counts must match')
    for a,b in zip(before['bands'],after['bands']):
        if a['band_id']!=b['band_id'] or abs(a['wavelength_nm']-b['wavelength_nm'])>1e-6 or abs(a['fwhm_nm']-b['fwhm_nm'])>1e-6:
            raise ValueError('Paired band order/wavelength_nm/fwhm_nm must match; do not compare different wavelengths')
    band_policy=manifest.get('band_policy')
    if not isinstance(band_policy,dict) or band_policy.get('good_band_strategy')!='intersection' or not isinstance(band_policy.get('exclude_band_ids'),list):
        raise ValueError('Explicit intersection good-band policy and exclude_band_ids required')
    excluded=band_policy['exclude_band_ids'];all_ids=[b['band_id'] for b in before['bands']]
    if any(not isinstance(x,str) or x not in all_ids for x in excluded) or len(set(excluded))!=len(excluded):raise ValueError('Excluded band IDs must be unique known bands')
    chosen=[i for i,(a,b) in enumerate(zip(before['bands'],after['bands'])) if a['good_band'] and b['good_band'] and a['band_id'] not in excluded]
    if len(chosen)<8:raise ValueError('At least eight jointly good bands must remain')
    grid=None;prepared=[];joint=None
    for phase,obs in zip(('before','after'),observations):
        cube=[];valid=None
        for i in chosen:
            item=obs['bands'][i];source=local_file(item.get('path'),base);inputs.add(source)
            value,usable,current,description=read_raster(source,item.get('band'),grid);grid=grid or current
            if grid['width']*grid['height']*len(chosen)>MAX_VALUES:raise ValueError('Retained spectral cube exceeds16,777,216 values; prepare smaller subsets')
            if description and description.startswith('HS_') and description!='HS_'+item['band_id']:
                raise ValueError('Raster spectral band description contradicts band_id')
            value=value*float(item['scale'])+float(item['offset']);usable &= np.isfinite(value)
            valid=usable if valid is None else valid&usable;cube.append(value)
        qpath=local_file(obs.get('valid_mask'),base);inputs.add(qpath)
        qa,qvalid,_,_=read_raster(qpath,1,grid)
        if not np.isin(qa[qvalid],[0,1]).all():raise ValueError('valid_mask must contain binary0/1')
        valid &= qvalid&(qa==1)
        prepared.append(np.stack(cube));joint=valid if joint is None else joint&valid
    if not joint.any():raise ValueError('No jointly valid pixels remain')
    for array in prepared:
        if np.any((array[:,joint]<-.1)|(array[:,joint]>1.5)):raise ValueError('Retained valid reflectance outside supported[-0.1,1.5]; verify scale/offset and masks')
    policy_path=local_file(manifest.get('policy_path'),base);inputs.add(policy_path);policy=load_json(policy_path);validate_policy(policy)
    selected=[before['bands'][i] for i in chosen]
    return {'before':prepared[0],'after':prepared[1],'valid':joint,'grid':grid,'manifest':manifest,'policy':policy,'policy_path':policy_path,
        'retained_bands':[{'band_id':b['band_id'],'wavelength_nm':b['wavelength_nm'],'fwhm_nm':b['fwhm_nm']} for b in selected],
        'excluded_band_ids':[x for x in all_ids if x not in {b['band_id'] for b in selected}],'input_paths':sorted(inputs)}


def run_manifest(analysis_manifest,output_dir):
    started=time.perf_counter();out=absolute(output_dir,'output_dir')
    if out.exists() and not out.is_dir():raise ValueError('output_dir must be a directory')
    prepared=prepare_inputs(analysis_manifest)
    result=cva(prepared['before'],prepared['after'],prepared['valid'],prepared['policy'])
    run_id='hyperspectral_cva_'+uuid4().hex;directory=out/run_id;directory.mkdir(parents=True,exist_ok=False)
    artifacts=[];valid=result['valid'];grid=prepared['grid']
    for kind,array,nodata,labels in [
        ('cva_magnitude',np.where(valid,result['magnitude'],FLOAT_NODATA).astype(np.float32),FLOAT_NODATA,None),
        ('spectral_difference',np.where(valid[None],result['difference'],FLOAT_NODATA).astype(np.float32),FLOAT_NODATA,None),
        ('mask_label',result['mask'],255,{'0':'below_threshold','1':'spectral_change_candidate','255':'invalid'}),
        ('valid_mask',valid.astype(np.uint8),None,{'0':'invalid','1':'valid'})]:
        values=array[None] if array.ndim==2 else array;path=directory/(kind+'.tif')
        with rasterio.open(path,'w',driver='GTiff',**grid,count=values.shape[0],dtype=values.dtype,nodata=nodata,compress='deflate') as d:
            d.write(values)
            if kind=='spectral_difference':
                for i,band in enumerate(prepared['retained_bands'],1):d.set_band_description(i,'after_minus_before_'+band['band_id'])
        artifact={'kind':kind,'path':str(path),'encoding':str(values.dtype),'nodata':nodata,'shape':[grid['height'],grid['width']],
            'bands':values.shape[0],'crs':grid['crs'].to_string(),'transform':list(grid['transform'])[:6]}
        if labels is not None:artifact['labels']=labels
        artifacts.append(artifact)
    record_path=directory/'result.json';artifacts.append({'kind':'run_record','path':str(record_path)})
    record={'schema_version':'0.1','run_id':run_id,'summary':f"{int((result['mask']==1).sum())} unvalidated class-agnostic hyperspectral change candidate pixels.",
        'artifacts':artifacts,'diagnostics':{'candidate_pixels':int((result['mask']==1).sum()),'valid_pixels':int(valid.sum()),'invalid_pixels':int((~valid).sum()),
            'retained_bands':prepared['retained_bands'],'retained_band_count':len(prepared['retained_bands']),'excluded_band_ids':prepared['excluded_band_ids'],
            'threshold':result['threshold'],'policy':prepared['policy'],'policy_sha256':sha256(prepared['policy_path']),
            'magnitude_definition':'sqrt(sum((reflectance_after-reflectance_before)^2)) over retained bands','magnitude_unit':'reflectance_l2',
            'automatic_coregistration':False,'area_unit':'pixel'},
        'warnings':['CVA magnitude is class-agnostic spectral change, not semantic class/cause or calibrated probability.',
            'Input sensor identity, wavelength/FWHM and harmonization are explicit metadata contracts, not automatic physical verification.',
            'The magnitude depends on the number and selection of retained bands; the threshold is an uncalibrated experimental policy, not universally transferable.',
            'Otsu is distribution-dependent; constant/weak/insufficient samples use a recorded magnitude floor. No real scene accuracy has been established.'],
        'elapsed_seconds':time.perf_counter()-started,
        'provenance':{'algorithm':'independent CVA L2 + Otsu/fixed experimental policy','device':'cpu','weights':'not_applicable',
            'reference':'https://github.com/ashnair1/changedet/blob/master/changedet/algos/cva.py',
            'source':prepared['manifest'].get('source',{'kind':'unspecified'}),'normalization':prepared['manifest']['normalization'],
            'inputs':[{'path':str(p),'sha256':sha256(p)} for p in prepared['input_paths']]}}
    record_path.write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return record
