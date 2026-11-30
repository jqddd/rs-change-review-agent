"""Georeferenced local adapter to official MATLAB IRG-McS and its MEX solver."""
from __future__ import annotations
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
from uuid import uuid4

import numpy as np
import rasterio
from scipy.io import loadmat, savemat

ROOT=Path(__file__).resolve().parents[2]
DIRECTORY=Path(__file__).resolve().parent
VENDOR=DIRECTORY/'vendor'
DEFAULT_GC=ROOT/'work/t13-implementation/GC/GC'
COMMIT='eec2afce73d9da749034354b7522c69c82c0404a'


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def _absolute(value,name):
    if not isinstance(value,str) or not value.strip() or not Path(value).is_absolute():
        raise ValueError(f'{name} must be an absolute local path')
    return Path(value).resolve()


def _file(value,base):
    if not isinstance(value,str) or not value.strip():
        raise ValueError('Missing local file reference')
    path=Path(value)
    if not path.is_absolute():path=base/path
    path=path.resolve()
    if not path.is_file():raise ValueError(f'Input file does not exist: {path}')
    return path


def _json(path):
    if path.stat().st_size>2_000_000:raise ValueError('Manifest/policy JSON exceeds 2MB')
    data=json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data,dict):raise ValueError('Expected JSON object')
    return data


def runtime_status():
    configured=os.environ.get('RS_MATLAB_BIN')
    executable=Path(configured) if configured else Path(shutil.which('matlab') or 'D:/Program Files/MATLAB/R2024a/bin/matlab.exe')
    gc=Path(os.environ.get('RS_IRG_GRAPHCUT_DIR',str(DEFAULT_GC)))
    if not executable.is_absolute() or not gc.is_absolute():raise ValueError('MATLAB and graphcut paths must be absolute')
    audit_path=DIRECTORY/'runtime_verified.json'
    audit=_json(audit_path) if audit_path.is_file() else {}
    mex=gc/'graphCutMex.mexw64'
    checked=bool(audit.get('native_smoke_passed') and audit.get('host')==platform.node()
        and str(executable.resolve())==audit.get('matlab_path')
        and mex.is_file() and sha256(mex)==audit.get('graphcut_sha256'))
    missing=[]
    if not executable.is_file():missing.append('MATLAB executable')
    if not mex.is_file():missing.append('graphCutMex.mexw64 and its licensed sources')
    if not (VENDOR/'auxi_funcs/SLIC_Cosegmentation_v2.p').is_file():missing.append('official SLIC p-code')
    return {'available':not missing,'historical_native_verification_for_this_host':checked and not missing,
        'matlab_path':str(executable),'graphcut_dir':str(gc),'missing':missing,
        'current_license_checked_by_discovery':False,'license_check_performed_inside_each_inference':True,
        'last_verification':audit or None}


def prepare_inputs(analysis_manifest):
    path=_absolute(analysis_manifest,'analysis_manifest')
    if not path.is_file():raise ValueError(f'analysis_manifest file does not exist: {path}')
    manifest=_json(path);base=path.parent
    if manifest.get('schema_version')!='0.1' or manifest.get('task')!='heterogeneous_irg_mcs':
        raise ValueError('Expected schema_version=0.1, task=heterogeneous_irg_mcs')
    grid=None;inputs={path};images=[];dates=[];types=[]
    def read(source,band):
        nonlocal grid
        with rasterio.open(source) as dataset:
            if dataset.driver!='GTiff' or dataset.crs is None:
                raise ValueError('All inputs must be georeferenced GeoTIFFs')
            if not 32<=dataset.width<=512 or not 32<=dataset.height<=512:
                raise ValueError('First IRG-McS service accepts prepared crops between 32 and 512 pixels per side')
            transform=dataset.transform
            if not np.isfinite(tuple(transform)).all() or abs(transform.determinant)==0:
                raise ValueError('Grid transform must be finite and invertible')
            candidate={'width':dataset.width,'height':dataset.height,'crs':dataset.crs,'transform':transform}
            if grid is not None and (candidate['width']!=grid['width'] or candidate['height']!=grid['height'] or candidate['crs']!=grid['crs'] or not np.allclose(tuple(transform),tuple(grid['transform']),rtol=0,atol=1e-9)):
                raise ValueError('Input grids differ; register/resample outside this service')
            grid=grid or candidate
            if isinstance(band,bool) or not isinstance(band,int) or not 1<=band<=dataset.count:
                raise ValueError('band must be a valid one-based integer')
            values=dataset.read(band,masked=True)
            if np.ma.getmaskarray(values).any() or not np.isfinite(values.data).all():
                raise ValueError('IRG-McS requires a fully valid crop; NoData cannot be silently filled')
            return np.asarray(values,dtype=np.float64)
    for phase in ('before','after'):
        obs=manifest.get(phase)
        if not isinstance(obs,dict) or obs.get('modality') not in {'optical','sar'} or not isinstance(obs.get('sensor'),str) or not obs['sensor'].strip():
            raise ValueError('Each observation requires modality optical/sar and an explicit sensor')
        try:dates.append(date.fromisoformat(obs['date']))
        except (KeyError,TypeError,ValueError) as exc:raise ValueError('Each observation requires an ISO date') from exc
        bands=obs.get('bands')
        if not isinstance(bands,list) or not 1<=len(bands)<=13:raise ValueError('Expected 1..13 explicitly scaled bands per observation')
        expected='linear_power' if obs['modality']=='sar' else 'reflectance'
        layers=[]
        for item in bands:
            if not isinstance(item,dict) or item.get('unit')!=expected:raise ValueError(f'{obs["modality"]} bands require unit={expected}')
            scale=item.get('scale');offset=item.get('offset')
            if isinstance(scale,bool) or isinstance(offset,bool) or not isinstance(scale,(int,float)) or not isinstance(offset,(int,float)) or not np.isfinite([scale,offset]).all() or scale<=0:
                raise ValueError('Every band requires explicit finite positive scale and finite offset')
            source=_file(item.get('path'),base);inputs.add(source)
            values=read(source,item.get('band'))*scale+offset
            if not np.isfinite(values).all():raise ValueError('Scaled input is non-finite')
            if obs['modality']=='sar' and np.any(values<=0):raise ValueError('SAR linear power must be positive; dB/DN screenshots are unsupported')
            layers.append(values)
        image=np.stack(layers,axis=-1)
        if np.ptp(image)<=np.finfo(float).eps:raise ValueError('Constant observation makes official min-max normalization undefined')
        quality=_file(obs.get('valid_mask'),base);inputs.add(quality)
        if not np.all(read(quality,1)==1):raise ValueError('This original graph algorithm requires a fully valid crop; every valid_mask pixel must be 1')
        images.append(image);types.append(obs['modality'])
    if not dates[0]<dates[1]:raise ValueError('before date must precede after date')
    policy_path=_file(manifest.get('policy_path'),base);inputs.add(policy_path);policy=_json(policy_path)
    ns=policy.get('superpixels');iterations=policy.get('iterations');lam=policy.get('lambda');seed=policy.get('rng_seed')
    if (policy.get('method')!='official_irg_mcs_v2' or policy.get('calibration_status')!='experimental' or not isinstance(policy.get('profile_id'),str) or not policy['profile_id'].strip()
            or isinstance(ns,bool) or not isinstance(ns,int) or not 400<=ns<=2000 or ns>=grid['width']*grid['height']//4
            or isinstance(iterations,bool) or not isinstance(iterations,int) or not 2<=iterations<=6
            or isinstance(lam,bool) or not isinstance(lam,(int,float)) or not .025<=lam<=.1
            or isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<=2**32-1):
        raise ValueError('Requires named experimental IRG-McS policy: 400..2000 superpixels, 2..6 iterations, lambda .025..1e-1 and fixed rng_seed')
    return {'before':images[0],'after':images[1],'types':types,'grid':grid,'manifest':manifest,
            'policy':policy,'policy_path':policy_path,'input_paths':sorted(inputs)}


def _quote(value):return "'"+str(value).replace("'","''")+"'"


def execute_matlab(prepared,directory):
    runtime=runtime_status()
    if not runtime['available']:raise ValueError('IRG-McS runtime missing: '+', '.join(runtime['missing']))
    input_path=directory/'matlab_input.mat';output_path=directory/'matlab_output.mat'
    policy=prepared['policy']
    savemat(input_path,{'before':prepared['before'],'after':prepared['after'],
        'type_before':prepared['types'][0],'type_after':prepared['types'][1],
        'vendor_dir':str(VENDOR),'graphcut_dir':runtime['graphcut_dir'],
        'Ns':policy['superpixels'],'Niter':policy['iterations'],'lambda':policy['lambda'],'rng_seed':policy['rng_seed']})
    command=f'addpath({_quote(DIRECTORY)}); run_irg_mcs({_quote(input_path)},{_quote(output_path)});'
    log_path=directory/'matlab.log'
    with log_path.open('w',encoding='utf-8') as stream:
        options={'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {}
        process=subprocess.Popen([runtime['matlab_path'],'-batch',command],cwd=directory,
            stdout=stream,stderr=subprocess.STDOUT,**options)
        try:
            return_code=process.wait(timeout=480)
        except subprocess.TimeoutExpired as exc:
            # MATLAB's Windows launcher starts a child engine. Only terminate
            # this invocation's process tree, never every MATLAB on the machine.
            if os.name=='nt':
                subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False)
            else:process.kill()
            process.wait(timeout=20)
            raise RuntimeError(f'MATLAB IRG-McS exceeded 480 seconds; its process tree was stopped; log={log_path}') from exc
    if return_code!=0 or not output_path.is_file():
        message=log_path.read_text(encoding='utf-8',errors='replace')[-2200:]
        raise RuntimeError(f'Official MATLAB IRG-McS failed, exit={return_code}; log={log_path}: {message}')
    data=loadmat(output_path,simplify_cells=True)
    return data,runtime,log_path


def run_manifest(analysis_manifest,output_dir):
    started=time.perf_counter();output=_absolute(output_dir,'output_dir')
    if output.exists() and not output.is_dir():raise ValueError('output_dir must be a directory')
    prepared=prepare_inputs(analysis_manifest)
    status=runtime_status()
    if not status['available']:raise ValueError('IRG-McS runtime missing: '+', '.join(status['missing']))
    run_id='irg_mcs_'+uuid4().hex;directory=output/run_id;directory.mkdir(parents=True,exist_ok=False)
    native,runtime,log=execute_matlab(prepared,directory)
    shape=(prepared['grid']['height'],prepared['grid']['width'])
    mask=np.asarray(native['mask'])
    if mask.shape!=shape or not np.isfinite(mask).all() or not np.isin(mask,[0,1]).all():raise RuntimeError('Native MRF output must be finite binary HxW')
    artifacts=[];grid=prepared['grid']
    for kind,array in [('mask_label',mask.astype(np.uint8)),('difference_forward',native['difference_forward']),
            ('difference_backward',native['difference_backward']),('difference_fused',native['difference_fused']),
            ('valid_mask',np.ones(shape,dtype=np.uint8))]:
        values=np.asarray(array)
        if values.shape!=shape or not np.isfinite(values).all():raise RuntimeError(f'Native {kind} has invalid shape/values')
        integer=kind in {'mask_label','valid_mask'};values=values.astype(np.uint8 if integer else np.float32)
        nodata=255 if kind=='mask_label' else None if kind=='valid_mask' else -9999
        path=directory/(kind+'.tif')
        with rasterio.open(path,'w',driver='GTiff',**grid,count=1,dtype=values.dtype,nodata=nodata,compress='deflate') as dataset:dataset.write(values,1)
        artifact={'kind':kind,'path':str(path),'encoding':str(values.dtype),'nodata':nodata,'shape':list(shape),'crs':grid['crs'].to_string(),'transform':list(grid['transform'])[:6]}
        if kind=='mask_label':artifact['labels']={'0':'unchanged_candidate','1':'change_candidate','255':'invalid'}
        if kind=='valid_mask':artifact['labels']={'0':'invalid','1':'valid'}
        artifacts.append(artifact)
    record_path=directory/'result.json';artifacts.append({'kind':'run_record','path':str(record_path)})
    native_meta=native['native_metadata']
    result={'schema_version':'0.1','run_id':run_id,'summary':f'{int(mask.sum())} class-agnostic change candidate pixels from official MATLAB IRG-McS; scene accuracy is unvalidated.',
        'artifacts':artifacts,'diagnostics':{'candidate_pixels':int(mask.sum()),'valid_pixels':mask.size,'invalid_pixels':0,
            'policy':prepared['policy'],'policy_sha256':sha256(prepared['policy_path']),'native':native_meta,
            'grid_alignment':'metadata match only; no registration estimated','requires_fully_valid_crop':True},
        'warnings':['Class-agnostic unsupervised change candidates do not identify buildings, damage grades or physical causes.',
            'Original global graph method is restricted here to fully valid prepared crops; missing pixels are rejected, not zero-filled.',
            'Native MATLAB, Image Processing/Statistics toolboxes and the separately licensed graphCut MEX are required.',
            'Policy is experimental and has no independent real-scene accuracy calibration.'],
        'elapsed_seconds':time.perf_counter()-started,
        'provenance':{'algorithm':'IRG-McS','device':'cpu','native_matlab':True,'python_reimplementation':False,
            'upstream_commit':COMMIT,'runtime':runtime,'graphcut_sha256':sha256(Path(runtime['graphcut_dir'])/'graphCutMex.mexw64'),
            'native_log_path':str(log),'source':prepared['manifest'].get('source',{'kind':'unspecified'}),
            'inputs':[{'path':str(p),'sha256':sha256(p)} for p in prepared['input_paths']]}}
    record_path.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return result
