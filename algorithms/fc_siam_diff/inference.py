"""T14 explicit scene normalization context and one OSCD-size inference window."""
from datetime import date
import json
from pathlib import Path
import time
from uuid import uuid4
import numpy as np
import rasterio
from rasterio.windows import Window, transform as window_transform
from . import backend

MAX_CONTEXT_PIXELS=1_048_576


def _json(path):
    if path.stat().st_size>2_000_000:
        raise ValueError('Manifest/policy JSON too large')
    value=json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value,dict):
        raise ValueError('Manifest/policy must be a JSON object')
    return value


def _absolute(value,name):
    if not isinstance(value,str) or not value.strip() or not Path(value).is_absolute():
        raise ValueError(f'{name} requires an absolute local path')
    return Path(value).resolve()


def _file(value,base):
    if not isinstance(value,str) or not value.strip():
        raise ValueError('Missing file reference')
    p=Path(value);p=p if p.is_absolute() else base/p
    p=p.resolve()
    if not p.is_file():
        raise ValueError(f'Local input file missing: {p}')
    return p


def _finite(value,name):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value):
        raise ValueError(f'{name} must be an explicit finite number')
    return float(value)


def _read(path,band,reference=None):
    if isinstance(band,bool) or not isinstance(band,int) or band<1:
        raise ValueError('band must be a positive one-based integer')
    with rasterio.open(path) as d:
        t=d.transform
        if d.driver!='GTiff' or d.crs is None or not d.crs.is_projected:
            raise ValueError('Projected GeoTIFF required, not RGB/PNG or geographic degrees')
        if d.width*d.height>MAX_CONTEXT_PIXELS or d.width<96 or d.height<96:
            raise ValueError('Normalization context must contain a 96x96 window and at most 1,048,576 pixels')
        if not np.isfinite(tuple(t)).all() or abs(t.b)>1e-9 or abs(t.d)>1e-9 or t.a<=0 or t.e>=0:
            raise ValueError('Finite north-up projected 10m grid required')
        _,factor=d.crs.linear_units_factor
        if not np.allclose([t.a*factor,-t.e*factor],[10,10],rtol=0,atol=1e-6):
            raise ValueError('T14 requires a prepared common 10m grid')
        grid={'width':d.width,'height':d.height,'crs':d.crs,'transform':t}
        if reference is not None and (grid['width']!=reference['width'] or grid['height']!=reference['height'] or grid['crs']!=reference['crs'] or not np.allclose(tuple(t),tuple(reference['transform']),atol=1e-9,rtol=0)):
            raise ValueError('Input context grids differ; align them before T14 inference')
        if band>d.count:
            raise ValueError('Requested raster band does not exist')
        raw=d.read(band,masked=True)
        values=raw.astype(np.float64).filled(np.nan)
        valid=~np.ma.getmaskarray(raw)&np.isfinite(values)
        description=d.descriptions[band-1]
    return values,valid,grid,description


def prepare_inputs(analysis_manifest):
    path=_absolute(analysis_manifest,'analysis_manifest')
    if not path.is_file():
        raise ValueError(f'analysis_manifest does not exist: {path}')
    m=_json(path);base=path.parent;inputs={path};profile=backend.checkpoint_profile()
    if m.get('schema_version')!='0.1' or m.get('task')!='multispectral_urban_change' or m.get('sensor')!='Sentinel-2':
        raise ValueError('Expected schema0.1 task=multispectral_urban_change sensor=Sentinel-2')
    context=m.get('normalization_context')
    if not isinstance(context,dict) or context.get('method')!='per_date_scalar_scene_zscore' or not isinstance(context.get('scene_id'),str) or not context['scene_id'].strip():
        raise ValueError('Explicit full-scene normalization_context and scene_id required; per-crop/per-band normalization unsupported')
    window=m.get('window')
    if not isinstance(window,dict) or set(window)!={'row_off','col_off','height','width'} or any(isinstance(v,bool) or not isinstance(v,int) for v in window.values()):
        raise ValueError('Explicit integer inference window row_off/col_off/height/width required')
    if window['height']!=96 or window['width']!=96 or min(window['row_off'],window['col_off'])<0:
        raise ValueError('Published configuration requires a nonnegative 96x96 inference window')
    reference=None;results={};normalization={};valids=[];dates=[]
    for phase in ('before','after'):
        obs=m.get(phase)
        if not isinstance(obs,dict) or obs.get('processing_level')!='L1C':
            raise ValueError('Published 13-band checkpoint requires Sentinel-2 L1C including B10; do not zero-pad L2A')
        try:dates.append(date.fromisoformat(obs['date']))
        except (KeyError,TypeError,ValueError) as exc:raise ValueError('ISO observation dates required') from exc
        layers=obs.get('bands')
        if not isinstance(layers,list) or len(layers)!=13:
            raise ValueError('All 13 published spectral bands are required in checkpoint order')
        arrays=[];radiometric_valid=None;calibrations=[]
        for index,(item,band_name,resolution) in enumerate(zip(layers,profile['bands'],profile['native_resolution_m'])):
            if not isinstance(item,dict) or item.get('band_name')!=band_name or item.get('native_resolution_m')!=resolution or item.get('unit')!='toa_reflectance':
                raise ValueError('Spectral order, native resolution and toa_reflectance unit must match the published checkpoint')
            scale=_finite(item.get('scale'),'scale');offset=_finite(item.get('offset'),'offset')
            if scale<=0:raise ValueError('Reflectance scale must be positive')
            calibrations.append((scale,offset))
            source=_file(item.get('path'),base);inputs.add(source)
            values,valid,grid,description=_read(source,item.get('band'),reference)
            reference=reference or grid
            if description in profile['bands'] and description!=band_name:
                raise ValueError('Raster band description contradicts the declared spectral band')
            values=values*scale+offset;valid &= np.isfinite(values)
            radiometric_valid=valid if radiometric_valid is None else radiometric_valid & valid
            arrays.append(values)
        if len(set(calibrations))!=1:
            raise ValueError('This published normalization requires the same affine scale/offset for all bands at each date')
        array=np.stack(arrays)
        if not radiometric_valid.any():raise ValueError('No radiometrically valid scene pixels')
        samples=array[:,radiometric_valid]
        mean=float(samples.mean());std=float(samples.std())
        if not np.isfinite(std) or std<=1e-12:
            raise ValueError('Scene has zero/near-zero spectral standard deviation; cannot normalize')
        array=(array-mean)/std
        array[:,~radiometric_valid]=0
        qpath=_file(obs.get('valid_mask'),base);inputs.add(qpath)
        q,qvalid,_,_=_read(qpath,1,reference)
        if not np.isin(q[qvalid],[0,1]).all():raise ValueError('Explicit quality valid_mask must be binary 0/1')
        valid=radiometric_valid&qvalid&(q==1)
        normalization[phase]={'mean':mean,'std':std,'radiometric_valid_pixels':int(radiometric_valid.sum()),
            'radiometric_invalid_pixels':int((~radiometric_valid).sum()),'statistics_scope':'entire supplied date-scene across all 13 channels',
            'quality_mask_used_for_statistics':False,'missing_data_statistics_adaptation':bool((~radiometric_valid).any())}
        row,col=window['row_off'],window['col_off']
        if row+96>reference['height'] or col+96>reference['width']:
            raise ValueError('Inference window is outside the supplied normalization scene')
        results[phase]=np.ascontiguousarray(array[:,row:row+96,col:col+96],dtype=np.float32)
        valids.append(valid[row:row+96,col:col+96])
    if not dates[0]<dates[1]:raise ValueError('before date must strictly precede after date')
    valid=valids[0]&valids[1]
    if not valid.any():raise ValueError('No jointly valid pixels in inference window')
    policy_path=_file(m.get('policy_path'),base);inputs.add(policy_path);policy=_json(policy_path)
    if policy.get('method')!='published_fc_siam_diff_argmax' or policy.get('calibration_status')!='experimental' or not isinstance(policy.get('profile_id'),str) or not policy['profile_id'].strip():
        raise ValueError('Named experimental published_fc_siam_diff_argmax policy required')
    crop_grid={**reference,'height':96,'width':96,'transform':window_transform(Window(col,row,96,96),reference['transform'])}
    return {**results,'valid':valid,'grid':crop_grid,'context_grid':reference,'normalization':normalization,
        'manifest':m,'policy':policy,'policy_path':policy_path,'input_paths':sorted(inputs),'window':window}


def run_manifest(analysis_manifest,output_dir):
    started=time.perf_counter();out=_absolute(output_dir,'output_dir')
    if out.exists() and not out.is_dir():raise ValueError('output_dir must be a directory')
    data=prepare_inputs(analysis_manifest);model=backend.get_backend()
    prediction=model.predict(data['before'],data['after'])
    probability=prediction['probability'];labels=prediction['labels'];valid=data['valid']
    if (not isinstance(probability,np.ndarray) or probability.shape!=(96,96) or not np.isfinite(probability).all()
            or np.any((probability<0)|(probability>1)) or not isinstance(labels,np.ndarray) or labels.shape!=(96,96)
            or labels.dtype!=np.uint8 or not np.isin(labels,[0,1]).all()):
        raise RuntimeError('Backend must provide finite probability and binary uint8 96x96 labels')
    run_id='fc_siam_diff_'+uuid4().hex;directory=out/run_id;directory.mkdir(parents=True,exist_ok=False)
    mask=np.where(valid,labels,255).astype(np.uint8);artifacts=[]
    for kind,values,nodata,taxonomy in [
        ('urban_change_probability',np.where(valid,probability,-9999).astype(np.float32),-9999,None),
        ('mask_label',mask,255,{'0':'no_urban_change_candidate','1':'urban_change_candidate','255':'invalid'}),
        ('valid_mask',valid.astype(np.uint8),None,{'0':'invalid','1':'valid'})]:
        path=directory/(kind+'.tif')
        with rasterio.open(path,'w',driver='GTiff',**data['grid'],count=1,dtype=values.dtype,nodata=nodata,compress='deflate') as target:target.write(values,1)
        artifact={'kind':kind,'path':str(path),'encoding':str(values.dtype),'nodata':nodata,'shape':[96,96],
            'crs':data['grid']['crs'].to_string(),'transform':list(data['grid']['transform'])[:6]}
        if taxonomy is not None:artifact['labels']=taxonomy
        artifacts.append(artifact)
    record_path=directory/'result.json';artifacts.append({'kind':'run_record','path':str(record_path)})
    result={'schema_version':'0.1','run_id':run_id,
        'summary':f'{int((mask==1).sum())} provisional urban-change candidate pixels from published 13-band FC-Siam-diff; no fusion or accuracy claim.',
        'artifacts':artifacts,'diagnostics':{'candidate_pixels':int((mask==1).sum()),'valid_pixels':int(valid.sum()),'invalid_pixels':int((~valid).sum()),
            'normalization':data['normalization'],'inference_window':data['window'],'policy':data['policy'],
            'policy_sha256':backend.sha256(data['policy_path']),'label_decision':'argmax over two log-softmax channels; ties class0',
            'input_coregistration':'grid metadata match only','fusion_implemented':False,'planned_10_band_configuration_implemented':False},
        'warnings':['Published reproduction task checkpoint; not an original FC-Siam author release and not independently validated here.',
            '13-band L1C configuration includes 60m bands resampled upstream to a 10m grid; this creates no additional spatial detail.',
            'Scene statistics are calculated before cropping, separately for each date. QA masks screen output and do not remove valid cloudy reflectance from normalization.',
            'NoData is excluded from statistics and filled with zero after normalization; this is a deployment adaptation, and missing/cloud pixels can affect neighboring predictions.',
            'One 96x96 window per call; no automatic resampling, registration or whole-scene tiling. No S1/S2 fusion or generic land-cover interpretation.'],
        'elapsed_seconds':time.perf_counter()-started,'provenance':{**model.provenance(),'source':data['manifest'].get('source',{'kind':'unspecified'}),
            'normalization_context':data['manifest']['normalization_context'],'inputs':[{'path':str(p),'sha256':backend.sha256(p)} for p in data['input_paths']]}}
    record_path.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    return result
