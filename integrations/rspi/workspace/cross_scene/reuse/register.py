"""Pre-lock code and catalogues. Only archived first answers are imported after the source batches close."""
from pathlib import Path
import sys,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
use_imports()
from mcp_services.cross_scene.live_bridge import plan_goal,field_names
from mcp_services.cross_scene.followup import GUIDE
from datetime import datetime,timezone
class Capture:
    def chat(self,msg):
        self.messages=msg
        return '{}'
def message(q):
    capture=Capture()
    plan_goal(capture,q['question'],field_names(q['inputs']))
    return capture.messages
def profile(mode):
    cfg,entries=order(mode)
    return [key(message(entries[k]))for k in cfg['order']]
def local_lock():
    paths=[R/f for f in ('common.py','register.py','test_adapter.py','PLAN.md','adapter.py','gate.py','driver.mjs','worker.py','audit.py','host.mjs','web.mjs')]
    paths+=[W/'agent/extensions/rs-reuse.ts',W/'agent/mcp.json']
    for tag,n in JOBS.values():
        paths+=[D/'protocol'/(tag+'.'+v+'.json')for v in ('job','entries')]
    paths+=[D/p for p in ('memory_control/release.json','confirmation/history.json','deepseek/release.json','ds_readback.py','ds_audit.py',
                 'monitor_audit.py','monitor_score.py','monitor_publish.py','setup_tools.py','report.py','release/endpoint.json',
                 'discovery/audit.json','discovery/services.json','discovery/tools.json','active_comparison/PLAN.md')]
    paths+=[S/'agent_framework'/(m+'.py') for m in ('adaptive','tool_selection','mcp_bridge','vision_scene')]
    paths+=[S/'mcp_services/cross_scene'/(m+'.py') for m in ('live_bridge','tasks','followup','pipeline','selector')]
    for m,h in read(D/'memory_control/release.json')['files'].items():ensure(Path(m),h)
    stamp_utc=read(LOCK)['utc']if LOCK.exists() else datetime.now(timezone.utc).isoformat()
    data=dict(utc=stamp_utc,files=stamp(paths),jobs={job:{'tag':tag,'n':n,'signatures':len(set(profile(job)))}for job,(tag,n)in JOBS.items()})
    write(LOCK,data)
    print('local code and tasks',len(data['files']),filehash(LOCK))
    return data
def release():
    from ds_readback import proof,verify
    need(LOCK.exists(),'pre-lock required')
    locked=local_lock()
    need(not (D/'deepseek/relay.json').exists(),'close all calls first')
    paths=[];jobs={}
    for job,(tag,n) in JOBS.items():
        receipt=proof(tag)
        arc,usage=verify(receipt['batch'])
        cfg,entries=order(job)
        need(arc.name==tag and arc.order==cfg['order'] and len(arc.order)==n and arc.catalog==entries,'wrong origin')
        need(arc.evidence()==read(arc.base/'report/evidence.json') and usage==read(arc.base/'report/audit.json'),'wrong audit')
        need(arc.closed['guide']==digest(GUIDE) and cfg['history']==filehash(D/'confirmation/history.json'),'context differs')
        first={}
        for i,k in enumerate(arc.order,1):
            f=arc.base/'live'/k
            prompt=read(f/'planner.json')[0]
            event=read(f/'prompt-evidence.json')[0]
            msg=message(entries[k])
            need(prompt['data']==json.loads(msg[1]['content']) and prompt['prompt_sha256']==digest(msg[0]['content']),'user data changed')
            need(event['effective']==digest(msg[0]['content']+GUIDE) and event['response']==digest(prompt['raw']),'reply or effective prompt mismatch')
            sig=key(msg)
            if sig in first:continue
            first[sig]=dict(position=i,reply=prompt['raw'],response=event['response'],effective=event['effective'])
        need(len(first)==locked['jobs'][job]['signatures'],'first occurrence count mismatch')
        f=R/(job+'.first.json')
        write(f,first)
        paths.append(f)
        jobs[job]=dict(source=tag,count=n,original_batch=arc.batch,original_report=receipt['report_sha256'],original_closed=filehash(arc.base/'closed.json'),
              original_calls=usage['usage']['api'],unique=len(first),first=filehash(f),order=digest('\n'.join(arc.order)))
    write(REG,dict(guard=filehash(LOCK),files=stamp(paths),jobs=jobs))
    print('sealed replay',filehash(REG))
if __name__=='__main__':
    if sys.argv[1:]==['--profiles']:
        for name in JOBS:
            xs=profile(name);print(name,len(xs),len(set(xs)))
    elif sys.argv[1:]==['--lock']:local_lock()
    elif sys.argv[1:]==['--source']:release()
    else:raise ValueError('use --profiles, --lock or --source')
