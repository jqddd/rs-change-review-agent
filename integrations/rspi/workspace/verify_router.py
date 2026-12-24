"""Exercise the documented router cases with only local stdio services and public data."""
import asyncio
import hashlib
import json
import os
import tempfile
from pathlib import Path
from demo import HERE, PY, SRC, digest, setup, write, ClientSession, StdioServerParameters, stdio_client

async def main():
    os.umask(0o077)
    root=Path(tempfile.mkdtemp(prefix='routes-',dir=HERE/'runs'))
    print(root,flush=True)
    proj, job, pin=setup(root,7,0,256,'quick')
    for key,q,t,expected in [
            ('missing','请检测两期影像的建筑变化','T01','scene_c_job_unavailable'),
            ('legacy','请检测两期影像的道路变化','T02','legacy_configuration_unavailable'),
            ('comma','请检测两期影像的建筑变化，我接受估计。','T01','estimate_permission_conflict'),
            ('bound','请检测两期影像的建筑变化。我接受估计结果。','T01','routed')]:
        file=root/(key+'.txt')
        file.write_text(q,encoding='utf-8')
        args=['-B','-m','mcp_services.scene_router.server','--question-file',str(file),'--question-sha256',digest(file)]
        if key in ('comma','bound'):
            binding=hashlib.sha256((digest(file)+':'+pin).encode('ascii')).hexdigest()
            args+=['--job',str(job),'--job-binding-sha256',binding]
        server=StdioServerParameters(command=str(PY),args=args,cwd=str(SRC),env={
            'PYTHONPATH':str(HERE/'deps'),'PYTHONUTF8':'1','DEEPSEEK_API_KEY':'','OPENAI_API_KEY':'',
            'PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'})
        out=[]
        async with stdio_client(server) as streams:
            async with ClientSession(*streams) as c:
                await c.initialize()
                names=sorted(a.name for a in (await c.list_tools()).tools)
                if 'route' not in names or 'run_legacy' not in names:
                    raise RuntimeError(names)
                for action, fields in [('route',dict(task_id=t)),('inspect',{}),
                        ('detect',{'backend':'tinycd'}),('review',{}),('statistics',{'questions':{'building':['pixels','regions']}})]:
                    res=await c.call_tool(action,fields)
                    data=json.loads(res.content[0].text)
                    print(key,action,data,flush=True)
                    out.append({'tool':action,'data':data})
                    if res.isError or (action=='route' and expected not in (data.get('status'),data.get('reason'))):
                        raise RuntimeError(data)
                    if key!='bound':
                        break
                    if action=='inspect' and (data.get('reason')!='inputs_inspected' or 'tinycd' not in data.get('backends',[])):
                        raise RuntimeError(data)
                    if data.get('outcome')=='diagnosis':
                        raise RuntimeError(data)
        write(root/(key+'.json'),dict(tools=names,steps=out))
        if key=='bound' and (data.get('public_delivery') is not True or data.get('changed_pixels')!=9106):
            raise ValueError('Check public regression receipt')
if __name__=='__main__':
    asyncio.run(main())
