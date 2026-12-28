"""Official native COLD flexible-band retrospective segmentation, not an online state tool."""
from __future__ import annotations
from contextlib import redirect_stdout
import csv
from datetime import date
import hashlib
import json
from pathlib import Path
import sys
import time
from uuid import uuid4
import zipfile

import numpy as np

BANDS=['blue','green','red','nir','swir1','swir2']
VERSION='1.1.1'
POLICY_KEYS={'profile_id','calibration_status','minimum_clear_observations','minimum_history_days',
    'p_cg','conse','gap_days','lam','tmask_b1_index','tmask_b2_index','trajectory_interval_days','empirical_category_threshold'}
RULE_NAMES={1:'land_disturbance_empirical_hypothesis',2:'regrowth_empirical_hypothesis',3:'afforestation_empirical_hypothesis'}


def sha256(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def _absolute(value,name):
    if not isinstance(value,str) or not value.strip() or not Path(value).is_absolute():
        raise ValueError(f'{name} must be an absolute local path')
    return Path(value).resolve()


def _file(value,base):
    if not isinstance(value,str) or not value.strip():raise ValueError('Missing local file reference')
    path=Path(value);path=path if path.is_absolute() else base/path;path=path.resolve()
    if not path.is_file():raise ValueError(f'Local file does not exist: {path}')
    return path


def _json(path):
    if path.stat().st_size>2*1024*1024:raise ValueError('Manifest/policy JSON exceeds 2 MiB')
    value=json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value,dict):raise ValueError('Expected JSON object')
    return value


def _numeric(value,name,lower,upper):
    if type(value) not in (int,float) or not np.isfinite(value) or not lower<=value<=upper:
        raise ValueError(f'{name} must be finite in [{lower},{upper}]')
    return value


def _policy(path,expected_hash):
    p=_json(path)
    if set(p)!=POLICY_KEYS or not isinstance(p['profile_id'],str) or not p['profile_id'].strip() or p['calibration_status']!='experimental':
        raise ValueError('Expected exactly the documented named experimental COLD policy fields')
    if sha256(path)!=expected_hash:raise ValueError('policy_sha256 does not match the policy file')
    for name,lo,hi in [('minimum_clear_observations',48,10000),('minimum_history_days',730,20000),('conse',1,11),('trajectory_interval_days',10,365)]:
        if type(p[name]) is not int or not lo<=p[name]<=hi:raise ValueError(f'Invalid integer policy {name}')
    _numeric(p['p_cg'],'p_cg',.500001,.99999)
    _numeric(p['gap_days'],'gap_days',30,3650)
    _numeric(p['lam'],'lam',0,10000)
    _numeric(p['empirical_category_threshold'],'empirical_category_threshold',-10000,-.00001)
    if p['tmask_b1_index']!=2 or p['tmask_b2_index']!=5 or type(p['tmask_b1_index']) is not int or type(p['tmask_b2_index']) is not int:
        raise ValueError('This six-band profile fixes one-based TMask indices 2=green and 5=SWIR1')
    return p


def load_series(analysis_manifest):
    manifest_path=_absolute(analysis_manifest,'analysis_manifest')
    if not manifest_path.is_file():raise ValueError(f'analysis_manifest file does not exist: {manifest_path}')
    m=_json(manifest_path);base=manifest_path.parent
    if m.get('schema_version')!='0.1' or m.get('task')!='historical_cold':
        raise ValueError('Expected schema0.1 task=historical_cold')
    identity=m.get('identity')
    if (not isinstance(identity,dict) or identity.get('bands')!=BANDS or identity.get('units')!='reflectance_scaled_10000'
            or any(not isinstance(identity.get(k),str) or not identity[k].strip() for k in ['pixel_id','sensor','processing_level'])):
        raise ValueError('Explicit optical point/sensor/processing identity and six scaled-reflectance bands required')
    spatial=identity.get('spatial_reference')
    if not isinstance(spatial,dict) or spatial.get('type') not in {'unreferenced_point','raster_pixel'}:
        raise ValueError('Explicit unreferenced_point or raster_pixel spatial_reference required')
    if spatial['type']=='unreferenced_point':
        if not isinstance(spatial.get('source_id'),str) or not spatial['source_id'].strip():raise ValueError('Unreferenced point requires source_id')
    else:
        transform=spatial.get('transform')
        if (not isinstance(spatial.get('crs'),str) or not spatial['crs'].strip() or not isinstance(transform,list) or len(transform)!=6
                or any(type(v) not in (int,float) or not np.isfinite(v) for v in transform)
                or transform[0]*transform[4]-transform[1]*transform[3]==0
                or any(type(spatial.get(k)) is not int or spatial[k]<0 for k in ['row','column'])):
            raise ValueError('Raster point needs finite invertible affine, CRS and nonnegative integer row/column')
    series_path=_file(m.get('series_path'),base)
    with zipfile.ZipFile(series_path) as archive:
        if sum(item.file_size for item in archive.infolist())>32*1024*1024:raise ValueError('NPZ expanded size exceeds point-series limit')
    with np.load(series_path,allow_pickle=False) as archive:
        if set(archive.files)!={'dates','values','qa'}:raise ValueError('Series NPZ must contain exactly dates/values/qa')
        arrays={name:archive[name].copy() for name in archive.files}
    dates,values,qa=arrays['dates'],arrays['values'],arrays['qa']
    n=len(dates) if dates.ndim==1 else 0
    if not 48<=n<=28000 or values.shape!=(n,6) or qa.shape!=(n,):raise ValueError('Expected dates[N], values[N,6], qa[N], 48..28000 observations')
    if any(a.dtype.hasobject or not np.issubdtype(a.dtype,np.integer) for a in (dates,values,qa)):
        raise ValueError('Dates/scaled reflectance/QA must be integer arrays; no pickled or floating arrays')
    if np.any(np.diff(dates)<=0):raise ValueError('Dates must be strictly increasing; duplicates and implicit sorting are forbidden')
    if dates[0]<date(1984,1,1).toordinal() or dates[-1]>date(2100,12,31).toordinal():raise ValueError('Dates outside the point profile 1984..2100 range')
    try:as_of=date.fromisoformat(m['as_of']).toordinal()
    except (KeyError,TypeError,ValueError) as exc:raise ValueError('Explicit ISO as_of date required') from exc
    if dates[-1]>as_of:raise ValueError('Future observations later than as_of are forbidden')
    if not np.isin(qa,[0,1,2,3,4,255]).all():raise ValueError('QA must be explicit cfmask 0 clear/1 water/2 shadow/3 snow/4 cloud/255 fill')
    usable=np.isin(qa,[0,1])
    if np.any((values[usable]<=0)|(values[usable]>=10000)) or np.any((values < -9999)|(values>65535)):
        raise ValueError('Usable optical reflectance must be integer scaled10000 strictly inside (0,10000); flag fill via QA')
    policy_path=_file(m.get('policy_path'),base);policy=_policy(policy_path,m.get('policy_sha256'))
    usable_dates=dates[usable]
    if len(usable_dates)<policy['minimum_clear_observations'] or len(usable_dates)<2 or usable_dates[-1]-usable_dates[0]<policy['minimum_history_days']:
        raise ValueError('Insufficient usable observation count/history span for the provisional dense COLD profile')
    return {'manifest':m,'manifest_path':manifest_path,'identity':identity,'dates':np.ascontiguousarray(dates,dtype=np.int64),
        'values':np.ascontiguousarray(values,dtype=np.int64),'qa':np.ascontiguousarray(qa,dtype=np.int64),
        'series_path':series_path,'policy':policy,'policy_path':policy_path,'usable':usable,'as_of':as_of}


def native_detect(context):
    import pyxccd
    p=context['policy']
    with redirect_stdout(sys.stderr):
        result=pyxccd.cold_detect_flex(context['dates'],context['values'],context['qa'],lam=p['lam'],p_cg=p['p_cg'],
            conse=p['conse'],pos=1,output_cm=False,gap_days=p['gap_days'],tmask_b1_index=p['tmask_b1_index'],tmask_b2_index=p['tmask_b2_index'])
    if not isinstance(result,np.ndarray) or result.ndim!=1 or result.dtype.hasobject or not result.size or result.size>40:
        raise RuntimeError('Native COLD returned no supported segment model; provide adequate usable dense history')
    required={'t_start','t_end','t_break','num_obs','category','change_prob','coefs','rmse','magnitude'}
    if not required.issubset(result.dtype.names or []):raise RuntimeError('Unexpected native COLD structured dtype')
    if not np.isfinite(result['coefs']).all() or not np.isfinite(result['rmse']).all() or not np.isfinite(result['magnitude']).all():
        raise RuntimeError('Native COLD returned non-finite fit fields')
    return result


def summarize_segments(native,context):
    from pyxccd.utils import getcategory_cold_flex
    segments=[];breaks=[]
    for i,record in enumerate(native):
        category=int(record['category']);start=int(record['t_start']);end=int(record['t_end']);day=int(record['t_break'])
        change_prob=int(record['change_prob']);ncoefs=category%10
        if ncoefs not in {1,4,6,8} or not date(1984,1,1).toordinal()<=start<=end<=context['dates'][-1]:
            raise RuntimeError('Native COLD segment has unsupported dates/coefficient category')
        if not 0<=change_prob<=100 or day<0 or day>context['dates'][-1]:raise RuntimeError('Invalid native COLD breakpoint/support fields')
        segment={'segment_index':i,'t_start':start,'start_date':date.fromordinal(start).isoformat(),
            't_end':end,'end_date':date.fromordinal(end).isoformat(),'t_break':day,
            'break_date':date.fromordinal(day).isoformat() if day else None,'num_observations':int(record['num_obs']),
            'native_category':category,'number_of_coefficients':ncoefs,'native_change_support_percent':change_prob,
            'coefficient_order':['intercept','slope_times10000','cos_annual','sin_annual','cos_semiannual','sin_semiannual','cos_trimodal','sin_trimodal'],
            'coefs':record['coefs'][:6,:8].tolist(),'rmse':record['rmse'][:6].tolist(),'magnitude':record['magnitude'][:6].tolist()}
        segments.append(segment)
        if day:
            empirical=None
            if change_prob==100 and i+1<len(native):
                code=int(getcategory_cold_flex(native,i,3,2,4,t_c=context['policy']['empirical_category_threshold']))
                empirical={'code':code,'name':RULE_NAMES[code],'source':'official pyxccd.utils.getcategory_cold_flex',
                    'is_semantic_ground_truth':False,'independent_validation':False}
            breaks.append({'segment_index':i,'ordinal':day,'date':date.fromordinal(day).isoformat(),
                'confirmed_by_native_consecutive_rule':change_prob==100,'native_change_support_percent':change_prob,
                'native_support_is_calibrated_probability':False,'magnitude':record['magnitude'][:6].tolist(),
                'empirical_spectral_rule':empirical,'cause_identified':False})
    return segments,breaks


def trajectory_rows(native,context):
    from pyxccd.utils import predict_ref
    days=np.arange(int(context['dates'][0]),int(context['dates'][-1])+1,context['policy']['trajectory_interval_days'])
    for day in days:
        index=next((i for i,r in enumerate(native) if int(r['t_start'])<=day<=int(r['t_end'])),None)
        row={'date':date.fromordinal(int(day)).isoformat(),'ordinal':int(day),'segment_index':index,'model_supported':int(index is not None)}
        for band in BANDS:row[band]=''
        if index is not None:
            record=native[index];num=int(record['category'])%10
            for band_index,band in enumerate(BANDS):
                coefs=record['coefs'][band_index]
                # The official predict_ref helper expects >=4 coefficients;
                # constant-only native models contain just their intercept.
                row[band]=float(coefs[0]) if num==1 else float(predict_ref(coefs[:num],int(day),num_coefficients=num))
        yield row


def run_manifest(analysis_manifest,output_dir):
    import pyxccd
    if pyxccd.__version__!=VERSION:raise RuntimeError('Pinned COLD profile requires official pyxccd1.1.1')
    started=time.perf_counter();out=_absolute(output_dir,'output_dir')
    if out.exists() and not out.is_dir():raise ValueError('output_dir must be a directory')
    context=load_series(analysis_manifest);native=native_detect(context);segments,breaks=summarize_segments(native,context)
    run_id='cold_'+uuid4().hex;directory=out/run_id;directory.mkdir(parents=True,exist_ok=False)
    arrays_path=directory/'native_segments.npz';np.savez_compressed(arrays_path,segments=native,bands=np.array(BANDS))
    segment_path=directory/'segments.json';segment_path.write_text(json.dumps({'algorithm':'official_pyxccd_cold_flex','bands':BANDS,'segments':segments,'breakpoints':breaks},indent=2,allow_nan=False)+'\n',encoding='utf-8')
    trajectory_path=directory/'trajectory.csv'
    with trajectory_path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=['date','ordinal','segment_index','model_supported',*BANDS]);writer.writeheader();writer.writerows(trajectory_rows(native,context))
    breaks_path=directory/'breakpoints.csv'
    with breaks_path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=['segment_index','date','ordinal','native_change_support_percent','confirmed_by_native_consecutive_rule','empirical_rule_code',*[f'{b}_magnitude' for b in BANDS]])
        writer.writeheader()
        for b in breaks:
            writer.writerow({k:b[k] for k in ['segment_index','date','ordinal','native_change_support_percent','confirmed_by_native_consecutive_rule']}|{'empirical_rule_code':b['empirical_spectral_rule']['code'] if b['empirical_spectral_rule'] else ''}|dict(zip([f'{x}_magnitude' for x in BANDS],b['magnitude'])))
    record_path=directory/'result.json'
    artifacts=[{'kind':'native_segments','path':str(arrays_path),'encoding':'safe NPZ structured dtype, allow_pickle=False'},
        {'kind':'segments','path':str(segment_path)},{'kind':'trajectory','path':str(trajectory_path),'coordinate_system':'point time series'},
        {'kind':'breakpoints','path':str(breaks_path)},{'kind':'run_record','path':str(record_path)}]
    confirmed=sum(b['confirmed_by_native_consecutive_rule'] for b in breaks)
    result={'schema_version':'0.1','run_id':run_id,'summary':f'Official retrospective COLD fitted {len(native)} segments and {confirmed} confirmed spectral break(s) for one point; causes unconfirmed.',
        'artifacts':artifacts,'diagnostics':{'segment_count':len(native),'break_count':len(breaks),'confirmed_break_count':confirmed,'breakpoints':breaks,
            'observations':len(context['dates']),'usable_clear_or_water_observations':int(context['usable'].sum()),
            'first_observation':date.fromordinal(int(context['dates'][0])).isoformat(),'last_observation':date.fromordinal(int(context['dates'][-1])).isoformat(),
            'as_of':context['manifest']['as_of'],'analysis_type':'retrospective','online_detection_delay_reported':False,
            'policy':context['policy'],'policy_sha256':sha256(context['policy_path']),'calibrated':False},
        'warnings':['Dense-history single-point retrospective COLD, not whole-raster processing, online S-CCD or annual LandTrendr.',
            'Native change_prob is algorithm support in 0..100, not an independently calibrated probability.',
            'Official empirical disturbance/regrowth/afforestation categories are spectral hypotheses using later fitted segments; no forest extent, causal diagnosis or restoration success is established.',
            'Trajectory only within native fitted segment support; gaps and times outside support remain empty, with no extrapolation.',
            'No thermal band is fabricated: six optical bands use the official COLD flexible-band API.'],
        'elapsed_seconds':time.perf_counter()-started,'provenance':{'algorithm':'official pyxccd.cold_detect_flex','pyxccd_version':VERSION,'numpy_version':np.__version__,
            'device':'cpu','identity':context['identity'],'source':context['manifest'].get('source',context['manifest'].get('source_preparation',{'kind':'unspecified'})),
            'bands':BANDS,'tmask_indices_one_based':[2,5],'thermal_band_used':False,
            'inputs':[{'path':str(p),'sha256':sha256(p)} for p in [context['manifest_path'],context['series_path'],context['policy_path']]]}}
    record_path.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    return result
