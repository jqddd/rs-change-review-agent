"""T17 native M3C2, preserving point identities, coordinates and unknown support."""
from datetime import date
import csv
import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess
import time
from uuid import uuid4
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DIRECTORY=Path(__file__).resolve().parent
DEFAULT_EXE=ROOT/'work/t17-implementation/CloudCompare/CloudCompare.exe'
MAX_POINTS=200_000


def sha256(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def _json(path):
    if path.stat().st_size>2_000_000:raise ValueError('Manifest/policy JSON exceeds 2MB')
    result=json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(result,dict):raise ValueError('Expected JSON object')
    return result


def _absolute(value,name):
    if not isinstance(value,str) or not value.strip() or not Path(value).is_absolute():raise ValueError(f'{name} must be an absolute local path')
    return Path(value).resolve()


def _file(value,base):
    if not isinstance(value,str) or not value.strip():raise ValueError('Missing local file reference')
    path=Path(value);path=(path if path.is_absolute() else base/path).resolve()
    if not path.is_file():raise ValueError(f'Input file does not exist: {path}')
    return path


def _number(value,name):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value):raise ValueError(f'{name} must be an explicit finite number')
    return float(value)


def runtime_status():
    package_path=DIRECTORY/'runtime_package.json'
    package=_json(package_path) if package_path.is_file() else {}
    default=ROOT/package.get('executable_relative',str(DEFAULT_EXE))
    exe=Path(os.environ.get('RS_CLOUDCOMPARE_BIN',str(default)))
    if not exe.is_absolute():raise ValueError('RS_CLOUDCOMPARE_BIN must be an absolute path')
    if platform.system() == 'Darwin':
        # An operator-approved local native smoke record is required for this exact app and plugin.
        plugin = exe.parent.parent / 'PlugIns' / 'ccPlugins' / 'libQM3C2_PLUGIN.dylib'
        plugins = [plugin] if plugin.is_file() and exe.parent.name == 'MacOS' else []
        audit_path = Path(os.environ.get('RS_M3C2_MAC_VERIFICATION', ''))
        audit = _json(audit_path) if audit_path.is_absolute() and audit_path.is_file() else {}
        if audit.get('platform') != 'Darwin-' + platform.machine() or audit.get('native_smoke_passed') is not True:
            audit = {}
    else:
        plugins=list(exe.parent.glob('plugins/*M3C2*.dll')) if exe.is_file() else []
        audit_path=DIRECTORY/'runtime_verified.json';audit=_json(audit_path) if audit_path.is_file() else {}
    checked=bool(exe.is_file() and plugins and audit.get('native_smoke_passed') and sha256(exe)==audit.get('executable_sha256') and sha256(plugins[0])==audit.get('plugin_sha256'))
    return {'available':exe.is_file() and bool(plugins),'executable':str(exe.resolve()),
        'm3c2_plugin':str(plugins[0]) if plugins else None,'historically_verified_binary':checked,
        'requires_native_runtime':True,'native_smoke_passed':checked,'verification':audit or None}


def prepare_inputs(analysis_manifest):
    path=_absolute(analysis_manifest,'analysis_manifest')
    if not path.is_file():raise ValueError(f'analysis_manifest does not exist: {path}')
    m=_json(path);base=path.parent;inputs={path};arrays={};frames=[];dates=[]
    if m.get('schema_version')!='0.1' or m.get('task')!='pointcloud_m3c2':raise ValueError('Expected schema0.1 task=pointcloud_m3c2')
    for phase in ('before','after'):
        obs=m.get(phase)
        if not isinstance(obs,dict) or obs.get('format')!='xyz_csv':raise ValueError('Each observation requires xyz_csv with exact x,y,z header')
        frame=obs.get('coordinate_system')
        if (not isinstance(frame,dict) or frame.get('unit')!='metre' or frame.get('type') not in {'projected','local_cartesian'}
            or not isinstance(frame.get('id'),str) or not frame['id'].strip()
            or not isinstance(frame.get('vertical_reference'),str) or not frame['vertical_reference'].strip()):
            raise ValueError('Explicit coordinate system identity, metre unit and vertical reference required')
        frames.append(frame)
        try:dates.append(date.fromisoformat(obs['date']))
        except (TypeError,ValueError,KeyError) as exc:raise ValueError('ISO observation dates required') from exc
        source=_file(obs.get('path'),base);inputs.add(source)
        if source.stat().st_size>60_000_000:raise ValueError('Point CSV exceeds 60MB limit')
        with source.open(encoding='utf-8-sig') as stream:
            if stream.readline().strip()!='x,y,z':raise ValueError('Point CSV must have exact x,y,z header and only coordinates')
        values=np.loadtxt(source,delimiter=',',skiprows=1,dtype=np.float64,ndmin=2)
        if values.ndim!=2 or values.shape[1]!=3 or not 20<=len(values)<=MAX_POINTS or not np.isfinite(values).all():raise ValueError('Expected 20..200000 finite XYZ points; missing coordinates unsupported')
        if len(np.unique(values,axis=0))!=len(values):raise ValueError('Duplicate XYZ points must be resolved upstream to preserve point identity')
        arrays[phase]=values
    if frames[0]!=frames[1]:raise ValueError('Both clouds must declare the same coordinate frame and units')
    if not dates[0]<dates[1]:raise ValueError('before date must strictly precede after date')
    registration=m.get('registration')
    if not isinstance(registration,dict) or registration.get('aligned') is not True or not isinstance(registration.get('error_source'),str) or not registration['error_source'].strip():
        raise ValueError('Explicit already-aligned registration declaration and error_source required')
    registration_error=_number(registration.get('error_m'),'registration error_m')
    if not 0<=registration_error<=10:raise ValueError('Registration error must be metres in [0,10]')
    policy_path=_file(m.get('policy_path'),base);inputs.add(policy_path);policy=_json(policy_path)
    if policy.get('method')!='native_cloudcompare_m3c2' or policy.get('calibration_status')!='experimental' or not isinstance(policy.get('profile_id'),str) or not policy['profile_id'].strip():raise ValueError('Named experimental native_cloudcompare_m3c2 policy required')
    if policy.get('normal_mode') not in {'vertical_positive_z','estimated_preferred_positive_z'}:raise ValueError('Explicit supported normal_mode required')
    for key in ('normal_diameter_m','projection_diameter_m','search_half_length_m'):
        if not 0<_number(policy.get(key),key)<=100:raise ValueError(f'{key} must be metres in (0,100]')
    minimum=policy.get('min_points');threads=policy.get('max_threads')
    if isinstance(minimum,bool) or not isinstance(minimum,int) or not 5<=minimum<=1000:raise ValueError('min_points must be integer [5,1000]')
    if isinstance(threads,bool) or not isinstance(threads,int) or not 1<=threads<=8:raise ValueError('max_threads must be integer [1,8]')
    origin=np.floor(arrays['before'].mean(axis=0))
    local={key:points-origin for key,points in arrays.items()}
    if max(np.max(np.abs(values)) for values in local.values())>10000:raise ValueError('Local span exceeds10km; subset the clouds to bound native float-coordinate precision')
    return {'manifest':m,'before':arrays['before'],'after':arrays['after'],'local':local,'origin':origin,
        'coordinate_system':frames[0],'registration_error':registration_error,'policy':policy,'policy_path':policy_path,'input_paths':sorted(inputs)}


def write_parameters(prepared,path):
    p=prepared['policy'];mode=3 if p['normal_mode']=='vertical_positive_z' else 0
    values={'M3C2VER':1,'NormalMode':mode,'NormalScale':p['normal_diameter_m'],
        'NormalMinScale':p['normal_diameter_m'],'NormalMaxScale':p['normal_diameter_m'],'NormalStep':p['normal_diameter_m'],
        'NormalUseCorePoints':'false','NormalPreferedOri':4,
        'SearchScale':p['projection_diameter_m'],'SearchDepth':p['search_half_length_m'],
        'SubsampleEnabled':'false','SubsampleRadius':0,'RegistrationErrorEnabled':'true','RegistrationError':prepared['registration_error'],
        'UseSinglePass4Depth':'false','PositiveSearchOnly':'false','UseMedian':'false','UseMinPoints4Stat':'true','MinPoints4Stat':p['min_points'],
        'ProjDestIndex':2,'UseOriginalCloud':'false','ExportStdDevInfo':'true','ExportDensityAtProjScale':'true',
        'MaxThreadCount':p['max_threads'],'UsePrecisionMaps':'false','PM1Scale':1,'PM2Scale':1}
    path.write_text('[General]\n'+'\n'.join(f'{k}={v}' for k,v in values.items())+'\n',encoding='utf-8')


def execute_native(prepared,directory,*,allow_verified_package_bootstrap=False):
    runtime=runtime_status()
    if not runtime['available']:raise ValueError('Native CloudCompare/M3C2 runtime missing; prepare official portable binary. No substitute detector is used.')
    if not runtime['historically_verified_binary'] and not allow_verified_package_bootstrap:raise ValueError('CloudCompare/M3C2 binary must match a locally verified runtime profile before deployment')
    for phase in ('before','after'):np.savetxt(directory/(phase+'.xyz'),prepared['local'][phase],fmt='%.12f')
    parameters=directory/'m3c2_parameters.ini';write_parameters(prepared,parameters)
    command=[runtime['executable'],'-SILENT','-C_EXPORT_FMT','ASC','-EXT','asc','-PREC','12','-SEP','COMMA','-ADD_HEADER',
        '-NO_TIMESTAMP','-AUTO_SAVE','ON','-O',str(directory/'before.xyz'),'-O',str(directory/'after.xyz'),'-M3C2',str(parameters)]
    log=directory/'cloudcompare.log';environment=os.environ.copy()
    # Official Windows portable2.13.2 includes only qwindows.dll, no offscreen plugin.
    # -SILENT selects CLI mode; CREATE_NO_WINDOW suppresses the console window.
    if os.name=='nt':environment['QT_QPA_PLATFORM']='windows'
    if platform.system() == 'Darwin':
        for key in ('QT_PLUGIN_PATH', 'QT_QPA_PLATFORM_PLUGIN_PATH', 'DYLD_INSERT_LIBRARIES', 'DYLD_LIBRARY_PATH'):
            environment.pop(key, None)
        environment['QT_QPA_PLATFORM'] = 'cocoa'
    options={'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {}
    with log.open('w',encoding='utf-8') as stream:
        try:completed=subprocess.run(command,cwd=directory,env=environment,stdout=stream,stderr=subprocess.STDOUT,timeout=300,check=False,**options)
        except subprocess.TimeoutExpired as exc:raise RuntimeError('This CloudCompare invocation exceeded300seconds') from exc
    candidates=list(directory.glob('*_M3C2.asc'))
    if completed.returncode!=0 or len(candidates)!=1:raise RuntimeError(f'Original CloudCompare M3C2 failed; exit={completed.returncode}; log={log}: '+log.read_text(encoding='utf-8',errors='replace')[-1800:])
    return candidates[0],parameters,log,runtime,command


def parse_native(path,prepared):
    with path.open(encoding='utf-8-sig') as stream:
        header=next(csv.reader([stream.readline().lstrip('/').strip()]))
    normalized=[''.join(c.lower() for c in h if c.isalnum()) for h in header]
    expected=['x','y','z','m3c2distance','distanceuncertainty','significantchange','npointscloud1','npointscloud2']
    if any(key not in normalized for key in expected):raise RuntimeError(f'Unrecognized native M3C2 fields: {header}')
    values=np.loadtxt(path,delimiter=',',skiprows=1,ndmin=2)
    columns={name:values[:,normalized.index(name)] for name in expected}
    if len(values)!=len(prepared['before']):raise RuntimeError('Native core-point count differs from source reference cloud')
    native_xyz=np.stack([columns[k] for k in ('x','y','z')],axis=1)
    tolerance=max(2e-6,float(np.max(np.abs(prepared['local']['before'])))*np.finfo(np.float32).eps*3)
    if not np.allclose(native_xyz,prepared['local']['before'],rtol=0,atol=tolerance):raise RuntimeError('Native output reordered/projected core points; cannot preserve source point indices')
    distance=columns['m3c2distance'];uncertainty=columns['distanceuncertainty'];significance=columns['significantchange']
    valid=np.isfinite(distance)&np.isfinite(uncertainty)&(uncertainty>=0)&np.isfinite(significance)
    valid &= (columns['npointscloud1']>=prepared['policy']['min_points'])&(columns['npointscloud2']>=prepared['policy']['min_points'])
    if not np.isin(significance[valid],[0,1]).all():raise RuntimeError('Native significance values are not0/1')
    labels=np.full(len(values),255,np.uint8);labels[valid]=significance[valid].astype(np.uint8)
    return columns,valid,labels,tolerance


def run_manifest(analysis_manifest,output_dir):
    started=time.perf_counter();out=_absolute(output_dir,'output_dir')
    if out.exists() and not out.is_dir():raise ValueError('output_dir must be a directory')
    data=prepare_inputs(analysis_manifest)
    if not runtime_status()['historically_verified_binary']:raise ValueError('Native CloudCompare/M3C2 runtime missing or not verified; no random/surrogate result is returned')
    run_id='m3c2_'+uuid4().hex;directory=out/run_id;directory.mkdir(parents=True,exist_ok=False)
    native,parameters,log,runtime,command=execute_native(data,directory)
    columns,valid,labels,tolerance=parse_native(native,data)
    target=directory/'point_changes.csv'
    with target.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['point_index','x','y','z','m3c2_distance_m','lod95_m','native_significant_change','valid','change_label','npoints_before','npoints_after'])
        for i,point in enumerate(data['before']):writer.writerow([i,*point,columns['m3c2distance'][i],columns['distanceuncertainty'][i],columns['significantchange'][i],int(valid[i]),int(labels[i]),columns['npointscloud1'][i],columns['npointscloud2'][i]])
    record_path=directory/'result.json'
    artifacts=[{'kind':'point_changes','path':str(target),'format':'CSV','coordinate_system':data['coordinate_system'],
        'point_index_reference':'zero-based row index in before CSV','labels':{'0':'not_significant','1':'significant_geometry_change','255':'invalid_or_insufficient_support'}},
        {'kind':'native_output','path':str(native),'format':'original CloudCompare ASCII'},
        {'kind':'native_parameters','path':str(parameters)}, {'kind':'native_log','path':str(log)}, {'kind':'run_record','path':str(record_path)}]
    result={'schema_version':'0.1','run_id':run_id,'summary':f'{int((labels==1).sum())} statistically significant geometric-change candidates, {int((~valid).sum())} points without reliable support; no semantic classes.',
        'artifacts':artifacts,'diagnostics':{'reference_points':len(labels),'valid_points':int(valid.sum()),'invalid_points':int((~valid).sum()),'significant_points':int((labels==1).sum()),
            'stable_points':int((labels==0).sum()),'policy':data['policy'],'policy_sha256':sha256(data['policy_path']),
            'normal_convention':data['policy']['normal_mode'],'positive_distance':'cloud2 minus cloud1 along oriented normal',
            'registration_error_m':data['registration_error'],'native_coordinate_tolerance_m':tolerance,'native_origin_shift':data['origin'].tolist()},
        'warnings':['Original M3C2 geometric evidence only; no object/semantic change class, cause or reliable volume measurement.',
            'NaN/unsupported native distances are retained and labeled255, never treated as unchanged or changed.',
            'Registration, CRS and metre units are declared input prerequisites; no registration or transformation is performed.',
            'Local coordinate shift bounds native single-precision coordinate error. Original before XYZ is restored exactly in output CSV.',
            'Experimental parameters have not been calibrated on independent real point clouds.'],
        'elapsed_seconds':time.perf_counter()-started,'provenance':{'algorithm':'original CloudCompare M3C2','device':'cpu','native_runtime':runtime,'command':command,
            'source':data['manifest'].get('source',{'kind':'unspecified'}),'coordinate_system':data['coordinate_system'],
            'inputs':[{'path':str(p),'sha256':sha256(p)} for p in data['input_paths']]}}
    record_path.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    return result
