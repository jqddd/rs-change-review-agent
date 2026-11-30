"""Prepared SAR power log-ratio / dB-difference with declared threshold policy.

The pair-wise formula follows the ASF NISAR Cookbook. This local wrapper is
not its NISAR HDF/isce3 preprocessing chain and does not infer change causes.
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

METHOD = 'prepared_sar_after_minus_before_db'
SOURCE = 'https://asfopensarlab.github.io/NISAR_Cookbook/nisar-gcov-sarchangedetectionmethods/'
MAX_PIXELS = 4_194_304
FLOAT_NODATA = -9999.0
MASK_NODATA = 255
BACKSCATTER_DB_RANGE = (-300.0,100.0)
PAIR_FIELDS = ('sensor','polarization','frequency_band','instrument_mode','orbit_direction',
               'relative_orbit','geometry_id','calibration')


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def absolute(value, field):
    if not isinstance(value,str) or not value.strip() or not Path(value).is_absolute():
        raise ValueError(f'{field} must be an absolute local path')
    return Path(value).resolve()


def local_file(value, base, field):
    if not isinstance(value,str) or not value.strip():
        raise ValueError(f'{field} requires a nonempty local file reference')
    path=Path(value)
    if not path.is_absolute():
        path=base/path
    path=path.resolve()
    if not path.is_file():
        raise ValueError(f'{field}: file does not exist: {path}')
    return path


def load_json(path):
    if path.stat().st_size>2_000_000:
        raise ValueError('Manifest/policy JSON exceeds 2 MB limit')
    value=json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(value,dict):
        raise ValueError('Manifest/policy JSON must be an object')
    return value


def number(value, name, minimum=None, maximum=None):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be an explicit finite number')
    if minimum is not None and value<minimum or maximum is not None and value>maximum:
        raise ValueError(f'{name} is outside the registered experimental policy bounds')
    return float(value)


def validate_metadata(item, field):
    if not isinstance(item,dict):
        raise ValueError(f'{field} must contain prepared SAR data and metadata')
    sensor=item.get('sensor')
    if sensor not in ('Sentinel-1','NISAR'):
        raise ValueError(f'{field}.sensor supports only prepared Sentinel-1 or NISAR GeoTIFF profiles')
    if item.get('polarization') not in ('VV','VH','HH','HV'):
        raise ValueError(f'{field}.polarization must be an explicit single power polarization')
    if sensor=='Sentinel-1':
        if item.get('frequency_band')!='C' or item.get('instrument_mode') not in ('IW','EW','SM'):
            raise ValueError('Sentinel-1 profile requires C-band and IW/EW/SM instrument_mode')
        maximum_orbit=175
    else:
        expected={'LSAR':'L','SSAR':'S'}
        if item.get('instrument_mode') not in expected or item.get('frequency_band')!=expected[item['instrument_mode']]:
            raise ValueError('NISAR prepared profile requires matched LSAR/L or SSAR/S')
        maximum_orbit=10000
    orbit=item.get('relative_orbit')
    if isinstance(orbit,bool) or not isinstance(orbit,int) or not 1<=orbit<=maximum_orbit:
        raise ValueError(f'{field}.relative_orbit must be a valid positive repeat-track identifier')
    if item.get('orbit_direction') not in ('ASCENDING','DESCENDING'):
        raise ValueError(f'{field}.orbit_direction must be ASCENDING or DESCENDING')
    for name in ('geometry_id','source_id'):
        if not isinstance(item.get(name),str) or not item[name].strip():
            raise ValueError(f'{field}.{name} is required')
    if item.get('calibration') not in ('sigma0','gamma0') or item.get('units') not in ('linear_power','db'):
        raise ValueError('Require calibration sigma0/gamma0 and units linear_power/db; raw DN, amplitude and screenshots are unsupported')
    if item.get('radiometric_calibrated') is not True or item.get('terrain_corrected') is not True:
        raise ValueError('Input must already be radiometrically calibrated and terrain corrected')
    scale=number(item.get('scale'),f'{field}.scale')
    if scale<=0:
        raise ValueError('Raster scale must be positive')
    number(item.get('offset'),f'{field}.offset')
    try:
        return date.fromisoformat(item.get('date'))
    except (TypeError,ValueError) as exc:
        raise ValueError(f'{field}.date must be an ISO YYYY-MM-DD date') from exc


def read_raster(path,band,reference=None):
    if isinstance(band,bool) or not isinstance(band,int) or band<1:
        raise ValueError('Raster band must be an explicit positive one-based integer')
    with rasterio.open(path) as dataset:
        if dataset.driver!='GTiff' or dataset.crs is None:
            raise ValueError('Expected a georeferenced GeoTIFF; unreferenced arrays and screenshots are unsupported')
        if dataset.width*dataset.height>MAX_PIXELS:
            raise ValueError(f'Raster exceeds {MAX_PIXELS} pixels; prepare aligned subsets first')
        if not np.isfinite(tuple(dataset.transform)).all() or abs(dataset.transform.determinant)==0:
            raise ValueError('A finite invertible raster transform is required')
        grid={'width':dataset.width,'height':dataset.height,'crs':dataset.crs,'transform':dataset.transform}
        if reference is not None and (grid['width']!=reference['width'] or grid['height']!=reference['height']
                or grid['crs']!=reference['crs'] or not np.allclose(tuple(grid['transform']),tuple(reference['transform']),rtol=0,atol=1e-9)):
            raise ValueError('SAR/quality grids differ: shape, CRS and transform must match; no automatic registration/resampling')
        if band>dataset.count:
            raise ValueError('Requested raster band does not exist')
        data=dataset.read(band,masked=True)
        values=data.astype(np.float64).filled(np.nan)
        valid=~np.ma.getmaskarray(data)&np.isfinite(values)
    return values,valid,grid


def to_db(values,valid,units):
    """Convert positive power to dB; dB inputs are already logarithmic."""
    result=np.full(values.shape,np.nan,dtype=np.float64)
    valid=np.asarray(valid,bool).copy() & np.isfinite(values)
    if units=='linear_power':
        valid &= values>0
        result[valid]=10*np.log10(values[valid])
    elif units=='db':
        result[valid]=values[valid]
    else:
        raise ValueError('Supported SAR units are linear_power or db')
    valid &= np.isfinite(result)
    if np.any((result[valid]<BACKSCATTER_DB_RANGE[0])|(result[valid]>BACKSCATTER_DB_RANGE[1])):
        raise ValueError('Prepared backscatter is outside the supported [-300,100] dB sanity range; verify calibration/units/NoData')
    return result,valid


def otsu_threshold(values,bins=256):
    """Histogram Otsu split using bin centers; None means no valid two-class split."""
    values=np.asarray(values,dtype=np.float64).ravel()
    if values.size<2 or not np.isfinite(values).all() or float(np.ptp(values))<=0:
        return None
    counts,edges=np.histogram(values,bins=bins,range=(float(values.min()),float(values.max())))
    centers=(edges[:-1]+edges[1:])/2
    weight1=np.cumsum(counts,dtype=np.float64)
    weight2=weight1[-1]-weight1
    moment=np.cumsum(counts*centers,dtype=np.float64)
    usable=(weight1>0)&(weight2>0)
    score=np.full(bins,-np.inf)
    score[usable]=(moment[-1]*weight1[usable]-moment[usable]*weight1[-1])**2/(weight1[usable]*weight2[usable])
    if not np.isfinite(score).any():
        return None
    return float(centers[int(np.argmax(score))])


def validate_policy(policy):
    if policy.get('schema_version')!='0.1' or policy.get('method')!=METHOD:
        raise ValueError(f'Policy requires schema_version=0.1 and method={METHOD}')
    if not isinstance(policy.get('profile_id'),str) or not policy['profile_id'].strip() or policy.get('calibration_status')!='experimental':
        raise ValueError('A named experimental policy is required; no operational calibration is registered')
    if policy.get('direction') not in ('increase','decrease','both'):
        raise ValueError('Policy direction must be increase, decrease or both')
    if policy.get('threshold_strategy') not in ('fixed','otsu'):
        raise ValueError('Policy threshold_strategy must be fixed or otsu')
    number(policy.get('minimum_change_db'),'minimum_change_db',0.000001,120)
    if policy['threshold_strategy']=='fixed':
        number(policy.get('fixed_threshold_db'),'fixed_threshold_db',0.000001,120)
    else:
        bins=policy.get('otsu_bins')
        samples=policy.get('otsu_min_valid_pixels')
        if isinstance(bins,bool) or not isinstance(bins,int) or not 16<=bins<=4096:
            raise ValueError('otsu_bins must be an integer in [16,4096]')
        if isinstance(samples,bool) or not isinstance(samples,int) or not 2<=samples<=MAX_PIXELS:
            raise ValueError('otsu_min_valid_pixels must be a positive sample requirement >=2')
        number(policy.get('otsu_min_dynamic_range_db'),'otsu_min_dynamic_range_db',0.000001,120)
        if policy.get('degenerate_otsu_behavior')!='use_minimum_change_db':
            raise ValueError('Degenerate Otsu requires the explicit use_minimum_change_db fallback policy')


def detect_changes(delta_db,valid,policy):
    validate_policy(policy)
    delta_db=np.asarray(delta_db,dtype=np.float64)
    valid=np.asarray(valid,bool)&np.isfinite(delta_db)
    if not valid.any():
        raise ValueError('No valid common pixels after SAR/quality/unit checks')
    direction=policy['direction']
    score=np.abs(delta_db) if direction=='both' else np.maximum(delta_db if direction=='increase' else -delta_db,0)
    values=score[valid]
    floor=float(policy['minimum_change_db'])
    reason=None
    raw_threshold=None
    if policy['threshold_strategy']=='fixed':
        threshold=max(floor,float(policy['fixed_threshold_db']))
    else:
        if values.size<policy['otsu_min_valid_pixels']:
            reason='insufficient_valid_samples'
        elif float(np.ptp(values))<policy['otsu_min_dynamic_range_db']:
            reason='insufficient_dynamic_range'
        else:
            raw_threshold=otsu_threshold(values,policy['otsu_bins'])
            if raw_threshold is None:
                reason='no_nonempty_otsu_class_split'
        threshold=floor if reason is not None else max(floor,raw_threshold)
    selected=valid&(score>threshold)
    mask=np.full(valid.shape,MASK_NODATA,np.uint8)
    mask[valid]=selected[valid].astype(np.uint8)
    labels=np.full(valid.shape,MASK_NODATA,np.uint8)
    labels[valid]=0
    labels[selected&(delta_db>0)]=1
    labels[selected&(delta_db<0)]=2
    return {'mask':mask,'direction':labels,'score':score,'valid':valid,
            'threshold':{'strategy':policy['threshold_strategy'],'raw_otsu_threshold_db':raw_threshold,
                         'minimum_change_db':floor,'actual_threshold_db':threshold,'comparison':'strict_greater_than',
                         'degenerate_otsu_fallback_reason':reason,
                         'degenerate_otsu_behavior':policy.get('degenerate_otsu_behavior'),
                         'valid_score_range_db':[float(values.min()),float(values.max())]}}


def run_manifest(analysis_manifest,output_dir):
    started=time.perf_counter()
    path=absolute(analysis_manifest,'analysis_manifest')
    if not path.is_file():
        raise ValueError(f'analysis_manifest file does not exist: {path}')
    output=absolute(output_dir,'output_dir')
    if output.exists() and not output.is_dir():
        raise ValueError('output_dir must be a directory')
    manifest=load_json(path)
    if manifest.get('schema_version')!='0.1' or manifest.get('task')!='sar_general_change':
        raise ValueError('Expected schema_version=0.1 and task=sar_general_change')
    before,after=manifest.get('before'),manifest.get('after')
    dates=[validate_metadata(item,name) for item,name in ((before,'before'),(after,'after'))]
    if not dates[0]<dates[1]:
        raise ValueError('before.date must precede after.date')
    for field in PAIR_FIELDS:
        if before[field]!=after[field]:
            raise ValueError(f'SAR pair metadata mismatch: {field}')
    inputs={path}
    reference=None
    arrays=[]
    validities=[]
    nonpositive_counts=[]
    for item,name in ((before,'before'),(after,'after')):
        source=local_file(item.get('path'),path.parent,f'{name}.path');inputs.add(source)
        values,valid,grid=read_raster(source,item.get('band'),reference)
        reference=reference or grid
        values=values*float(item['scale'])+float(item['offset'])
        valid &= np.isfinite(values)
        quality=local_file(item.get('valid_mask'),path.parent,f'{name}.valid_mask');inputs.add(quality)
        qa,qa_valid,_=read_raster(quality,1,reference)
        if not np.isin(qa[qa_valid],[0,1]).all():
            raise ValueError('valid_mask must contain only 0/1 or declared NoData')
        valid &= qa_valid&(qa==1)
        nonpositive_counts.append(int((valid&(values<=0)).sum()) if item['units']=='linear_power' else 0)
        db,valid=to_db(values,valid,item['units'])
        arrays.append(db);validities.append(valid)
    common=validities[0]&validities[1]
    if not common.any():
        raise ValueError('No valid common pixels after SAR/quality/unit checks')
    difference=np.full(common.shape,np.nan,np.float64)
    difference[common]=arrays[1][common]-arrays[0][common]
    policy_path=local_file(manifest.get('policy_path'),path.parent,'policy_path');inputs.add(policy_path)
    policy=load_json(policy_path)
    result=detect_changes(difference,common,policy)
    # Float32 exported diagnostics must remain finite; huge finite dB values are unsupported.
    if not np.isfinite(difference[common].astype(np.float32)).all():
        raise ValueError('SAR difference exceeds finite float32 output range')
    run_id='sar_change_'+uuid4().hex
    directory=output/run_id;directory.mkdir(parents=True,exist_ok=False)
    artifacts=[]
    for kind,array,nodata,labels in (
        ('signed_change_db',np.where(common,difference,FLOAT_NODATA).astype(np.float32),FLOAT_NODATA,None),
        ('change_magnitude_db',np.where(common,np.abs(difference),FLOAT_NODATA).astype(np.float32),FLOAT_NODATA,None),
        ('mask_label',result['mask'],MASK_NODATA,{'0':'below_threshold','1':'sar_change_candidate','255':'invalid'}),
        ('direction_label',result['direction'],MASK_NODATA,{'0':'below_threshold','1':'backscatter_increase_candidate','2':'backscatter_decrease_candidate','255':'invalid'}),
        ('valid_mask',common.astype(np.uint8),None,{'0':'invalid','1':'valid'})):
        target=directory/(kind+'.tif')
        with rasterio.open(target,'w',driver='GTiff',**reference,count=1,dtype=array.dtype,nodata=nodata,compress='deflate') as dataset:
            dataset.write(array,1)
        artifact={'kind':kind,'path':str(target),'encoding':str(array.dtype),'nodata':nodata,
                  'shape':list(common.shape),'crs':reference['crs'].to_string(),'transform':list(reference['transform'])[:6]}
        if labels is not None:artifact['labels']=labels
        artifacts.append(artifact)
    record_path=directory/'result.json'
    artifacts.append({'kind':'run_record','path':str(record_path)})
    warnings=['Unvalidated experimental backscatter-change candidates; threshold and independent scene accuracy are not calibrated.',
              'SAR changes may be caused by moisture, speckle, vegetation, geometry or structure; no building/flood/change-cause semantics are inferred.',
              'Only declared pair geometry and raster grid metadata are checked; no image registration, raw SAR calibration, terrain correction, speckle filtering or online data acquisition is performed.']
    if result['threshold']['degenerate_otsu_fallback_reason']:
        warnings.append('Otsu could not establish a supported histogram split; the explicitly configured minimum dB floor was used instead. Strong uniform shifts can pass this floor and require review.')
    record={'schema_version':'0.1','run_id':run_id,
        'summary':f"{int((result['mask']==1).sum())} experimental same-modality SAR change candidate pixels; no cause or object class assigned.",
        'artifacts':artifacts,'diagnostics':{'candidate_pixels':int((result['mask']==1).sum()),
            'increase_pixels':int((result['direction']==1).sum()),'decrease_pixels':int((result['direction']==2).sum()),
            'valid_pixels':int(common.sum()),'invalid_pixels':int((~common).sum()),
            'excluded_nonpositive_power_before_after':nonpositive_counts,
            'direction':policy['direction'],'threshold':result['threshold'],
            'policy':policy,'policy_sha256':sha256(policy_path),'scene_accuracy_validated':False,
            'area_unit':'pixel','smoothing':'none','actual_device':'cpu'},
        'warnings':warnings,'elapsed_seconds':time.perf_counter()-started,
        'provenance':{'algorithm':METHOD,'source_formula':SOURCE,'source_pipeline_equivalence':False,
            'device':'cpu','input_metadata_before':before,'input_metadata_after':after,
            'source':manifest.get('source',{'kind':'unspecified'}),
            'inputs':[{'path':str(item),'sha256':sha256(item)} for item in sorted(inputs)],
            'formula':'10*log10(after_power/before_power) = after_db-before_db; computed in dB domain after per-input explicit conversion',
            'weights':'not_applicable'}}
    record_path.write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return record
