"""Exercise T06-T18 manifest MCP services with real local stdio sessions.

This is a deployment/contract client, not an LLM scheduler or an accuracy test.
Algorithm fixtures carry their own synthetic/real-source declarations.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
from datetime import datetime, timedelta, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
SPECS={
    'dynamicworld_transition':{'task':'t06','tools':['rs_dynamicworld_detect_crop_conversions'],'resource':'rs://capabilities/dynamicworld_transition','manifest':'analysis_manifest.json'},
    'sccd_monitor':{'task':'t07','tools':['rs_sccd_initialize_monitor','rs_sccd_update_monitor'],'resource':'rs://capabilities/sccd_monitor','manifest':'manifest.json'},
    'sar_flood':{'task':'t08','tools':['rs_sentinel1_detect_new_flood'],'resource':'rs://capabilities/sar_flood','manifest':'analysis_manifest.json'},
    # Keep this tool/resource pair in sync with the task implementation.
    'burn_change':{'task':'t09','tools':['rs_dnbr_detect_burn_changes'],'resource':'rs://capabilities/burn_change','manifest':'analysis_manifest.json'},
    'bbunet':{'task':'t10','tools':['rs_bbunet_detect_new_landslides'],'resource':'rs://capabilities/bbunet','manifest':'analysis_manifest.json'},
    'changeos':{'task':'t11','tools':['rs_changeos_assess_building_damage'],'resource':'rs://capabilities/changeos','manifest':'analysis_manifest.json'},
    'sar_change':{'task':'t12','tools':['rs_sar_detect_general_changes'],'resource':'rs://capabilities/sar_change','manifest':'analysis_manifest.json'},
    'irg_mcs':{'task':'t13','tools':['rs_irg_mcs_detect_heterogeneous_changes'],'resource':'rs://capabilities/irg_mcs','manifest':'analysis_manifest.json'},
    'fc_siam_diff':{'task':'t14','tools':['rs_fc_siam_diff_detect_urban_changes'],'resource':'rs://capabilities/fc_siam_diff','manifest':'analysis_manifest.json'},
    'hyperspectral_cva':{'task':'t15','tools':['rs_cva_detect_hyperspectral_changes'],'resource':'rs://capabilities/hyperspectral_cva','manifest':'analysis_manifest.json'},
    'cold_monitor':{'task':'t16','tools':['rs_cold_detect_historical_breaks'],'resource':'rs://capabilities/cold_monitor','manifest':'analysis_manifest.json'},
    'm3c2':{'task':'t17','tools':['rs_m3c2_detect_geometric_changes'],'resource':'rs://capabilities/m3c2','manifest':'analysis_manifest.json'},
    'anychange':{'task':'t18','tools':['rs_anychange_detect_candidates','rs_anychange_query_point'],'resource':'rs://capabilities/anychange','manifest':'analysis_manifest.json'},
}
RESULT_FIELDS={'schema_version','run_id','summary','artifacts','diagnostics','warnings','elapsed_seconds','provenance'}


def require(value,message):
    if not value:raise AssertionError(message)


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def snapshot(directory):
    return {str(path.resolve()):digest(path) for path in sorted(directory.rglob('*')) if path.is_file()}


def verify_error(result,case):
    require(result.isError is True,f'{case}: invalid input returned success')
    messages=[block.text for block in result.content if getattr(block,'type',None)=='text']
    require(any(message.strip() for message in messages),f'{case}: error lacks diagnostic text')
    return {'case':case,'isError':True,'messages':messages}


def verify_result(result,output_dir):
    import numpy as np
    import rasterio
    require(result.isError is not True,'Valid call returned isError=true')
    payload=result.structuredContent
    require(isinstance(payload,dict) and RESULT_FIELDS.issubset(payload),'Missing structured result fields')
    require(payload['schema_version']=='0.1','Unexpected contract version')
    require(isinstance(payload['run_id'],str) and payload['run_id'],'Missing run_id')
    require(isinstance(payload['diagnostics'],dict) and isinstance(payload['provenance'],dict),'Diagnostics/provenance must be objects')
    require(isinstance(payload['warnings'],list),'Warnings must be a list')
    require(isinstance(payload['elapsed_seconds'],(int,float)) and math.isfinite(payload['elapsed_seconds']) and payload['elapsed_seconds']>=0,'Invalid elapsed_seconds')
    artifacts=payload['artifacts'];require(isinstance(artifacts,list) and artifacts,'Expected output artifacts')
    inspected=[];kinds=set();grid=None
    for artifact in artifacts:
        path=Path(artifact.get('path',''))
        require(path.is_absolute(),f'Artifact path is not absolute: {path}')
        path=path.resolve();require(path.is_relative_to(output_dir.resolve()),f'Artifact escaped requested output_dir: {path}')
        require(path.is_file() and path.stat().st_size>0,f'Missing/empty artifact: {path}')
        kind=artifact.get('kind');require(isinstance(kind,str) and kind not in kinds,'Duplicate or missing artifact kind');kinds.add(kind)
        item={'kind':kind,'path':str(path),'size_bytes':path.stat().st_size,'sha256':digest(path)}
        suffix=path.suffix.lower()
        if suffix in ('.tif','.tiff'):
            with rasterio.open(path) as dataset:
                require(dataset.crs is not None,f'GeoTIFF lost CRS: {path}')
                current=(dataset.width,dataset.height,dataset.crs.to_wkt(),tuple(dataset.transform))
                if grid is None:grid=current
                require(current==grid,f'Output raster grids disagree: {path}')
                data=dataset.read(masked=True);valid=data.compressed()
                require(np.isfinite(valid).all(),f'Non-finite output outside declared NoData: {path}')
                labels=artifact.get('labels')
                if isinstance(labels,dict) and np.issubdtype(np.dtype(dataset.dtypes[0]),np.integer):
                    declared={int(key) for key in labels}
                    # NoData is a separately declared encoding and may be absent from labels.
                    allowed=declared | ({int(dataset.nodata)} if dataset.nodata is not None else set())
                    require(set(np.unique(dataset.read())).issubset(allowed),f'Raster contains undeclared label IDs: {path}')
                item['raster']={'shape':[dataset.height,dataset.width],'bands':dataset.count,'crs':dataset.crs.to_string(),
                    'transform':list(dataset.transform)[:6],'dtype':list(dataset.dtypes),'nodata':dataset.nodata,
                    'valid_value_min':float(valid.min()) if valid.size else None,'valid_value_max':float(valid.max()) if valid.size else None}
        elif suffix=='.json':
            value=json.loads(path.read_text(encoding='utf-8'))
            require(isinstance(value,dict),f'Expected object JSON artifact: {path}')
            if kind=='run_record':require(value.get('run_id')==payload['run_id'],'Run record does not match returned run_id')
        elif suffix=='.npz':
            with np.load(path,allow_pickle=False) as archive:
                require(bool(archive.files),'State NPZ is empty')
                for key in archive.files:require(not archive[key].dtype.hasobject,'State NPZ contains unsafe object arrays')
                item['npz_arrays']=list(archive.files)
        elif suffix=='.csv':
            with path.open(encoding='utf-8-sig',newline='') as stream:
                reader=csv.DictReader(stream);fields=reader.fieldnames;rows=list(reader)
            require(bool(fields) and all(fields),f'CSV requires named columns: {path}')
            item['csv_columns']=fields;item['csv_rows']=len(rows)
            if kind=='point_changes':
                expected={'point_index','x','y','z','m3c2_distance_m','lod95_m','valid','change_label'}
                require(expected.issubset(fields) and rows,'Missing native point-change fields/rows')
                for index,row in enumerate(rows):
                    require(int(row['point_index'])==index,'Point index does not preserve source order')
                    require(all(math.isfinite(float(row[key])) for key in ('x','y','z')),'Invalid restored source coordinates')
                    valid=int(row['valid']);label=int(row['change_label'])
                    require(valid in (0,1) and label in (0,1,255),'Invalid point validity/label code')
                    require((valid==0 and label==255) or (valid==1 and label in (0,1)),'Missing correspondence mislabeled as unchanged/change')
                    if valid:require(math.isfinite(float(row['m3c2_distance_m'])) and math.isfinite(float(row['lod95_m'])) and float(row['lod95_m'])>=0,'Valid point lacks native distance/LOD95')
        inspected.append(item)
    by_kind={a['kind']:a for a in artifacts}
    if 'candidate_masks' in by_kind:
        with np.load(by_kind['candidate_masks']['path'],allow_pickle=False) as archive:masks=archive['masks']
        require(masks.dtype==bool and masks.ndim==3,'Candidate Mask set must be boolean NxHxW')
        metadata=json.loads(Path(by_kind['candidate_metadata']['path']).read_text(encoding='utf-8'))
        require(len(masks)==metadata['candidate_count']==len(metadata['candidates']),'Candidate set and metadata count mismatch')
        with rasterio.open(by_kind['mask_label']['path']) as dataset:union=dataset.read(1)
        expected=masks.any(axis=0) if len(masks) else np.zeros(union.shape,bool)
        require(np.array_equal(union==1,expected),'Candidate union disagrees with Mask set')
    return {'isError':False,'result':payload,'artifacts_verified':inspected}


async def validate_service(service,*,uv,run_dir,repeat,timeout,skip_analysis=False,device='cpu'):
    from mcp import ClientSession,StdioServerParameters
    from mcp.client.stdio import stdio_client
    spec=SPECS[service];directory=ROOT/'mcp_services'/service
    report={'service':service,'task_id':spec['task'].upper(),'status':'running','calls':[]}
    try:
        require((directory/'server.py').is_file(),f'Service entry missing: {directory}')
        require((directory/'uv.lock').is_file(),f'Service lock file missing: {directory}')
        require((directory/'.venv/Scripts/python.exe').is_file(),f'Isolated service environment missing: {directory}')
        fixture=ROOT/'RS-Dataset/mcp-smoke'/spec['task'];manifest=fixture/spec['manifest']
        if not manifest.is_file() and (fixture/'analysis_manifest.json').is_file():manifest=fixture/'analysis_manifest.json'
        if not skip_analysis:require(manifest.is_file(),f'Fixture manifest missing: {manifest}')
        original=snapshot(fixture) if fixture.is_dir() else {}
        env={'UV_CACHE_DIR':str(ROOT/'work/uv-cache'),'UV_PYTHON_INSTALL_DIR':str(ROOT/'work/uv-python'),
            'PYTHONIOENCODING':'utf-8','PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1',
            'TEMP':str(ROOT/'work/mcp-temp'),'TMP':str(ROOT/'work/mcp-temp')}
        if service in {'bbunet','changeos','fc_siam_diff','anychange'}:
            env['RS_DEVICE']=device
        args=['--directory',str(directory),'run','--frozen','--no-sync','python','server.py']
        params=StdioServerParameters(command=str(uv),args=args,cwd=str(ROOT),env=env)
        run_dir.mkdir(parents=True,exist_ok=False)
        report['command']=[str(uv),*args];report['stderr_log']=str(run_dir/'server_stderr.log')
        with (run_dir/'server_stderr.log').open('w',encoding='utf-8') as log:
            async with stdio_client(params,errlog=log) as (read,write):
                async with ClientSession(read,write,read_timeout_seconds=timedelta(seconds=timeout)) as session:
                    initialized=await session.initialize();report['initialize']=initialized.model_dump(mode='json',by_alias=True)
                    listed=await session.list_tools();names={tool.name for tool in listed.tools}
                    require(names==set(spec['tools']),f'Unexpected tool set: {sorted(names)}')
                    report['tools']=[tool.model_dump(mode='json',by_alias=True) for tool in listed.tools]
                    for tool in listed.tools:
                        expected={'analysis_manifest','output_dir'} | ({'state_path'} if 'update_monitor' in tool.name else set())
                        require(set(tool.inputSchema.get('properties',{}))==expected,f'Unexpected arguments for {tool.name}')
                        require(expected.issubset(tool.inputSchema.get('required',[])),f'Missing required argument declaration for {tool.name}')
                        require(bool(tool.outputSchema),'Missing machine-readable output schema')
                        require(tool.annotations is not None and tool.annotations.readOnlyHint is False,'File-producing tools must declare writes')
                        require(tool.annotations.destructiveHint is False and tool.annotations.openWorldHint is False,'Unexpected destructive/network capability')
                    resources=await session.list_resources();require(spec['resource'] in [str(item.uri) for item in resources.resources],'Capability resource missing')
                    content=await session.read_resource(spec['resource']);profile=json.loads(content.contents[0].text)
                    report['capability_profile']=profile
                    output=run_dir/'outputs';initial_tool=spec['tools'][0]
                    for case,arguments in [
                        ('missing_manifest',{'analysis_manifest':str(fixture/'not_existing_manifest.json'),'output_dir':str(output)}),
                        ('missing_required_argument',{'output_dir':str(output)})]:
                        result=await session.call_tool(initial_tool,arguments=arguments)
                        report['calls'].append(verify_error(result,case))
                    if not skip_analysis:
                        identities=set();paths=set();initial_payload=None
                        for index in range(repeat):
                            result=await session.call_tool(initial_tool,arguments={'analysis_manifest':str(manifest.resolve()),'output_dir':str(output.resolve())})
                            checked=verify_result(result,output);payload=checked['result']
                            require(payload['run_id'] not in identities,'Repeated call reused run_id')
                            current={a['path'] for a in payload['artifacts']};require(not current.intersection(paths),'Repeated call overwrote earlier artifacts')
                            identities.add(payload['run_id']);paths.update(current);initial_payload=initial_payload or payload
                            report['calls'].append({'case':f'valid_analysis_{index+1}',**checked})
                        if service=='sccd_monitor':
                            state=next(a['path'] for a in initial_payload['artifacts'] if a['kind']=='monitor_state')
                            state_inputs={a['path']:digest(Path(a['path'])) for a in initial_payload['artifacts'] if a['kind'] in {'monitor_state','monitor_arrays'}}
                            update=fixture/'update_manifest.json';require(update.is_file(),'SCCD update fixture missing')
                            result=await session.call_tool(spec['tools'][1],arguments={'analysis_manifest':str(update),'state_path':state,'output_dir':str(output)})
                            checked=verify_result(result,output)
                            require(checked['result']['run_id'] not in identities,'Update reused an initialization run_id')
                            require(not {a['path'] for a in checked['result']['artifacts']}.intersection(paths),'Update overwrote initialization artifacts')
                            report['calls'].append({'case':'valid_incremental_update',**checked})
                            for filename,case in [('wrong_identity_manifest.json','wrong_series_identity'),('replay_manifest.json','replayed_observation')]:
                                invalid=fixture/filename
                                require(invalid.is_file(),f'SCCD negative fixture missing: {filename}')
                                result=await session.call_tool(spec['tools'][1],arguments={'analysis_manifest':str(invalid),'state_path':state,'output_dir':str(output)})
                                report['calls'].append(verify_error(result,case))
                            require(all(digest(Path(path))==value for path,value in state_inputs.items()),'Incremental update changed its input state files')
                        if service=='anychange':
                            point_manifest=fixture/'point_manifest.json'
                            require(point_manifest.is_file(),'AnyChange point fixture missing')
                            result=await session.call_tool(spec['tools'][1],arguments={'analysis_manifest':str(point_manifest),'output_dir':str(output)})
                            checked=verify_result(result,output);payload=checked['result']
                            require(payload['run_id'] not in identities,'Point mode reused automatic run id')
                            require(payload['diagnostics'].get('mode')=='single_point','Point tool did not report point mode')
                            requested=json.loads(point_manifest.read_text(encoding='utf-8'))['point']
                            require(payload['diagnostics'].get('point')==requested,'Point coordinates/temporal identity changed')
                            require(not {a['path'] for a in payload['artifacts']}.intersection(paths),'Point mode overwrote automatic artifacts')
                            report['calls'].append({'case':'valid_single_point_query',**checked})
                            invalid=fixture/'invalid_point_manifest.json';require(invalid.is_file(),'Invalid point fixture missing')
                            result=await session.call_tool(spec['tools'][1],arguments={'analysis_manifest':str(invalid),'output_dir':str(output)})
                            report['calls'].append(verify_error(result,'point_outside_original_image'))
                    await session.send_ping()
        require(snapshot(fixture)==original,'Input fixture tree modified by service calls')
        report['inputs_unchanged']=True;report['status']='passed'
    except Exception as exc:
        report['status']='failed';report['error']=f'{type(exc).__name__}: {exc}'
    return report


def parse_args():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server',choices=['all','t11-t14','t15-t18',*SPECS],default='all')
    parser.add_argument('--uv',type=Path,default=ROOT/'work/mcp-tooling/bin/uv.exe')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'work/mcp-validation')
    parser.add_argument('--report',type=Path)
    parser.add_argument('--repeat',type=int,default=2)
    parser.add_argument('--timeout-seconds',type=float,default=180)
    parser.add_argument('--skip-analysis',action='store_true',help='Discover capabilities and test invalid inputs without running algorithms')
    parser.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu',help='Device for BBUnet, ChangeOS, FC-Siam-diff and AnyChange; classical algorithms remain CPU')
    args=parser.parse_args()
    if args.repeat<1 or args.timeout_seconds<=0:parser.error('repeat and timeout must be positive')
    return args


async def main_async(args):
    require(args.uv.is_file(),f'uv executable missing: {args.uv}')
    directory=args.output_dir.resolve()/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:8])
    directory.mkdir(parents=True,exist_ok=False)
    report={'started_at':datetime.now(timezone.utc).isoformat(),'mcp_sdk':version('mcp'),
        'scope':'Real stdio execution and file/metadata contract only; fixture source declarations do not establish real-scene accuracy or autonomous dispatch',
        'services':[]}
    groups={'t11-t14':['changeos','sar_change','irg_mcs','fc_siam_diff'],
            't15-t18':['hyperspectral_cva','cold_monitor','m3c2','anychange']}
    services=list(SPECS) if args.server=='all' else groups.get(args.server,[args.server])
    for service in services:
        print(f'Validating {service}...',flush=True)
        item=await validate_service(service,uv=args.uv.resolve(),run_dir=directory/service,
            repeat=args.repeat,timeout=args.timeout_seconds,skip_analysis=args.skip_analysis,device=args.device)
        report['services'].append(item);print(f"{service}: {item['status']}"+(f" ({item['error']})" if 'error' in item else ''),flush=True)
    report['status']='passed' if all(s['status']=='passed' for s in report['services']) else 'failed'
    path=(args.report or directory/'manifest_protocol_report.json').resolve();path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Report: {path}')
    return 0 if report['status']=='passed' else 1


if __name__=='__main__':
    try:raise SystemExit(asyncio.run(main_async(parse_args())))
    except (OSError,AssertionError,ImportError) as exc:
        print(f'Validation could not start: {exc}',file=sys.stderr);raise SystemExit(2)
