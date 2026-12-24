"""Offline, public LEVIR-CD test fixture for the local Scene C stdio gateway."""
import argparse
import asyncio
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
from PIL import Image
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).resolve().parent
SRC = HERE / 'source'
MAC = HERE.parents[1] / 'Change-Agent-Mac'
ARCHIVE = HERE.parent / 'm3-mac-test-20261221/downloads/levir_test.zip'
ENVS = MAC / 'work/mac-arm64/envs'
PY = ENVS / 'scene_review/bin/python'
WEIGHT = MAC / 'RS-Weight/tinycd/levir_best.pth'
ARCHIVE_SHA = '0bdf73ebd220f392fd58dea8b6cb0e369a8d8d2f59c29827d2349178e3131287'
PY_SHA = '379ceec4319ccb54353d1d415075ae60b386e5493b40905a22711fb01a4e6249'
sys.path.insert(0, str(SRC))
from scripts.scene_c_prepare import prepare

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def verify(path, pin):
    if digest(path) != pin:
        raise ValueError('SHA-256 不符，停止执行 ' + str(path))

def write(path, data):
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    return path

def config(root):
    tpl = json.loads((SRC/'examples/scene_c/experts/deployment.template.json').read_text())
    services = {}
    for alias in ('scene_review', 'tinycd'):
        service = tpl['services'][alias]
        py = ENVS/'tinycd/bin/python' if alias == 'tinycd' else PY
        entry = SRC/'mcp_services'/alias/'server.py'
        verify(py, PY_SHA)
        verify(entry, service['entry_sha256'])
        service.update(command=str(py), command_sha256=PY_SHA, cwd=str(entry.parent))
        service['args'][-1] = str(entry)
        services[alias] = service
    model = tpl['backends']['tinycd']
    verify(WEIGHT, model['checkpoint_sha256'])
    model['checkpoint'] = str(WEIGHT)
    services['tinycd']['env']['RS_WEIGHT_PATH'] = str(WEIGHT)
    return write(root/'deployment.json', dict(services=services, backends={'tinycd':model}))

def setup(root, number, x, y, mode):
    # Only accept the original public paired test archive and matching native windows.
    verify(ARCHIVE, ARCHIVE_SHA)
    project = root / 'project'
    inputs = project / 'inputs'
    inputs.mkdir(parents=True)
    names = [f'{epoch}/test_{number}.png' for epoch in ('A','B')]
    crops = [inputs/'T1.png', inputs/'T2.png']
    if x < 0 or y < 0 or x+256 > 1024 or y+256 > 1024:
        raise ValueError('Invalid LEVIR window')
    originals = {}
    with zipfile.ZipFile(ARCHIVE) as z:
        for name,dest in zip(names,crops,strict=True):
            raw = z.read(name)
            originals[name] = hashlib.sha256(raw).hexdigest()
            with Image.open(io.BytesIO(raw)) as im:
                if im.size != (1024,1024) or im.mode != 'RGB':
                    raise ValueError('Unexpected LEVIR input')
                im.crop((x,y,x+256,y+256)).save(dest)
    manifest = write(root/'manifest.json',dict(
        dataset='LEVIR-CD test',scope='offline public test only', archive_sha256=ARCHIVE_SHA,
        members=originals, native_xywh=[x,y,256,256], service_origin='scene-c-rspi/registered-native-grid',
        before_sha256=digest(crops[0]), after_sha256=digest(crops[1])))
    dep = config(root)
    rid = f'public-levir-test{number}-{x}-{y}'
    intent = 'strict' if mode=='strict' else 'estimate_allowed'
    # Source provenance is the dataset's A/B pairing at the identical published pixel window.
    # No claim that geometric accuracy has been verified. This release does not perform image registration.
    reg = write(root/'registration.json',dict(id=rid, target=[0,0,256,256], intent=intent,
        declared_source='levir',source='levir',before_sha256=digest(crops[0]),after_sha256=digest(crops[1]),
        manifest_sha256=digest(manifest), source_conflict=False, same_parent=True, temporal_pair=True,
        published_grid_comparable=True, purpose='local public benchmark only'))
    job, sha = prepare(deployment=dep, deployment_sha256=digest(dep),request_id=rid,
        before=crops[0], after=crops[1],target=[0,0,256,256],intent=intent,output=root/'template',
        declared_source='levir',manifest=manifest,registration=reg,registration_sha256=digest(reg),mcp=True)
    return project,job,sha

async def run(root, mode, number, x, y, *, workbench=False):
    if workbench:
        if (number,x,y) != (7,0,256):
            raise ValueError('工作台演示只绑定已核对的公开测试窗。')
        project = HERE/'workbench/project'
        web = HERE/'workbench/web.json'
        verify(web,'00dfaf38c560fbdbcfc905a609eb2cde5116f5c5f8064aa797e80284bc67ad96')
        verify(project/'inputs/T1.png','1300267524830286179d7289bf926a2a796ebc8b437bd5ed7b0bcedd80739dfd')
        verify(project/'inputs/T2.png','95e1562e5b562bf737d50cb3cf9b5e148cd43747356e6aa8fbd953ccc81e2980')
    else:
        project, job, sha = setup(root,number,x,y,mode)
        web = write(root/'web.json',dict(project_root=str(project),approved_jobs=[dict(path=str(job),sha256=sha)]))
    params = dict(command=str(PY),cwd=str(SRC),args=['-B','-m','mcp_services.scene_c.server',
        '--web-config', str(web), '--sha256',digest(web)],env={'PYTHONUTF8':'1','DEEPSEEK_API_KEY':'',
         'OPENAI_API_KEY':'','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONDONTWRITEBYTECODE':'1'})
    write(root/'mcp.json',{'mcpServers':{'scene_c':dict(**params,exposure='deferred', timeout=300)}})
    history = []
    async with stdio_client(StdioServerParameters(**params)) as streams:
        async with ClientSession(*streams) as client:
            await client.initialize()
            names = sorted(t.name for t in (await client.list_tools()).tools)
            print('MCP 工具',', '.join(names), flush=True)
            if names!=sorted(['start','inspect','detect','review','statistics','diagnose']):
                raise RuntimeError('Unexpected tool list')
            async def call(name, arguments):
                res = await client.call_tool(name,arguments)
                data = json.loads(res.content[0].text)
                history.append(dict(tool=name,args=arguments,response=data,isError=res.isError))
                write(root/f'{len(history):02}-{name}.json',history[-1])
                print(f"{name:<11} {data['reason']}", flush=True)
                if res.isError:
                    raise RuntimeError('MCP error in '+name)
                return data
            start = await call('start',{'attachments':['inputs/T1.png','inputs/T2.png'],'mode':mode})
            if 'job_id' not in start:
                raise RuntimeError('start failed')
            jid = start['job_id']
            for action in ['inspect','detect','review','statistics']:
                args = dict(job_id=jid)
                if action=='detect':
                    if data.get('reason')!='inputs_inspected' or 'tinycd' not in data.get('backends', []):
                        raise RuntimeError('No authorized backend')
                    args.update(backend='tinycd')
                data = await call(action,args)
                if data.get('outcome')=='diagnosis':
                    break
    work = project/'outputs/scene-c'/jid/'run'
    delivery = work/'job/customer-delivery'
    summary = dict(mode=mode,job_id=jid,tools=names,actions=history,decision=data,workbench=workbench)
    print('作业编号', jid)
    if data.get('public_delivery') is True:
        for filename in ('report.md','report.json','mask.png','support.png','overlay.png'):
            if not (delivery/filename).is_file():
                raise RuntimeError('Missing '+filename)
        summary['report'] = str(delivery/'report.md')
        report = json.loads((delivery/'report.json').read_text())
        for kind in ('mask','support','overlay'):
            verify(delivery/(kind+'.png'),report[kind]['sha256'])
        for key in ('changed_pixels','valid_pixels','region_count','outcome'):
            if report[key] != data[key]:
                raise ValueError('MCP 与报告不一致 '+key)
        print('结果类型',report['coverage'])
        print(f"有效区内变化 {data['changed_pixels']:,} / {data['valid_pixels']:,} 像素"
              f"（{report['change_ratio']:.2%}），共 {data['region_count']} 个连通区域。")
        print('Scene C 报告',delivery/'report.md')
    elif data.get('outcome')=='diagnosis' and not delivery.exists():
        print('工作台已停止，未生成交付报告。诊断代码为',data['reason'])
    else:
        raise RuntimeError('Unexpected result, inspect '+str(work))
    write(root/'result.json', summary)
    if 'report' in summary and (HERE/'RSPi/packages/extensions/report/dist/index.js').exists():
        import shutil
        node = Path(shutil.which("node") or "node")
        if node.is_file():
            env = {'HOME':str(HERE/'node-home'), 'PATH':'/usr/bin:/bin',
                   'PI_CODING_AGENT_DIR':str(HERE/'offline-agent'), 'LANG':'en_US.UTF-8'}
            subprocess.run([node,HERE/'publish-local.mjs',root],cwd=HERE,env=env,check=True)
            if workbench:
                print('在本地工作台刷新页面，打开「报告」并选择编号',jid[:8])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['quick','strict'], default='quick')
    parser.add_argument('--workbench', action='store_true',help='复用本机演示项目中已绑定的公开样本')
    parser.add_argument('--sample', nargs=3,type=int,metavar=('NUMBER','X','Y'), default=[7,0,256])
    args = parser.parse_args()
    os.umask(0o077)
    runs = HERE/'runs'
    runs.mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=args.mode+'-',dir=runs))
    print('本机公开样本演示', root, flush=True)
    asyncio.run(run(root, args.mode, *args.sample, workbench=args.workbench))

if __name__=='__main__':
    main()
