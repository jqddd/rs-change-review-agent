"""Read-only M3 and RSPi receipt checks for active comparisons, optional HTTP loopback readback."""
from pathlib import Path
import sys,hashlib,json,csv,re
from datetime import datetime,timezone
from urllib.parse import quote
from collections import Counter
HERE=Path(__file__).resolve().parent
D=HERE.parent
sys.path.insert(0,str(D))
import audit_no_m3 as m
import verify_visible as ui
from audit_no_m3 import SCENE,seen,checked,sha,safe,read,require
CORE=('check','control','sensorcheck','nextcontrol','dsprobe','dsfresh','dsmix','dsbase','joinedrule','tinyfixed')
WORDS=('rules-plain','rules-informal','rules-context')
CACHED=('reuse-fresh','reuse-mixed')
FINAL=('study',)
def report(mode):
    if mode in CORE:
        f=D/'logs'/('web-'+mode+'.json')
        if f.exists():return f,D/('runs' if mode=='check' else 'panels')/safe(read(f)['batch'])
    elif mode in WORDS or mode in CACHED:
        base=D/('wording' if mode in WORDS else 'reuse')
        f=base/'evidence'/('receipt-'+mode+'.json')
        if f.exists():return f,(D if mode in WORDS else base)/'runs'/safe(read(f)['batch'])
    elif mode=='study':
        f=HERE/'evidence/receipt-study.json'
        if f.exists():return f,HERE
    return None
def local(mode):
    f,base=report(mode);ws=read(f)
    folder=base/'report'
    rec=read(folder/'published.json');pub=read(folder/'publication.json')
    require(ws['method']=='RSPi WebSocket'and ws['batch']==rec['batch']==pub['batch'] and ws['task']==rec['task'],'RSPi event mismatch')
    require(any(z['type']=='rspi-report' for z in ws['frames']),'report event missing')
    p=Path(rec['report'])
    require(p==ui.PROJ/'outputs'/safe(rec['task'])/'report.md' and p.resolve()==p and ws['report']==str(p),'report path mismatch')
    man=read(p.parent/'manifest.json')
    require(man['status']=='done'and ui.PROJ/man['report']['path']==p,'task status changed')
    sha(p,rec['reportHash'])
    require(set(pub['digests'])=={Path(n).name for n in rec['files']}==set(pub['artifacts']),'artifact list')
    for filename in rec['files']:
        dest=Path(filename)
        require(dest.resolve()==p.parent/'agent'/dest.name,'moved artifact')
        sha(dest,pub['digests'][dest.name]);sha(folder/dest.name,pub['digests'][dest.name])
    return dict(batch=ws['batch'],task=ws['task'],session=ws['session'],report=rec['reportHash'],web=sha(f),files=len(rec['files'])+1)
def other(mode,allow):
    path,root=report(mode)
    b=read(path)['batch'];tr=read(root/'transport.json')
    require(tr['batch']==b,'wrong extra batch')
    summary=Counter();tools=Counter();scene=Counter()
    if mode in WORDS:
        require(tr['job']==mode and tr['mode']=='rules' and tr['study']==sha(D/'wording/lock.json')and tr['server']=='rs_cross_scene_workbench','unknowable wording origin')
        rows=tr['receipts']
        for row in rows:
            p=root/safe(row['key'])
            r=checked(p/'result.json',row['checksum'])
            require(r['batch']==b and not r['geometry_verified'] and r['planner']=='diagnostic_rules','unexpected wording run')
            summary['geometry_false']+=1
            inv=read(p/'invocations.json')if (p/'invocations.json').is_file()else []
            require([z['tool']for z in inv]==[z['tool']for z in r['calls']],'missing function call')
            for call in inv:seen(call,allow,tools,summary)
            if r['scene']:
                require(not r['scene']['geometry_verified'],'geometry changed')
                for call in r['scene']['stages']:seen(call,SCENE,scene,summary)
        require(len(rows)==len({z['key']for z in rows})==24,'size')
    else:
        require(tr['job']==mode and tr['server']=='rs_cross_scene_reuse'and tr['release']==sha(D/'reuse/release.json'),'wrong reuse')
        seal=checked(root/'closed.json',tr['receipt']['sha256'])
        rows=seal['receipts']
        require(len(rows)==tr['receipt']['count']==(966 if mode=='reuse-fresh'else 1087),'unknown size')
        for k,h in rows.items():
            p=root/'live'/safe(k)
            r=checked(root/'decisions'/(k+'.json'),h)
            inv=checked(p/'invocations.json',r['files']['invocations.json'])
            trace=checked(p/'adaptive_result.json',r['files']['adaptive_result.json'])
            require(trace['alignment_confirmed'] is True,'unexpected gate')
            summary['bypass']+=1
            require([z['tool']for z in inv]==[z['tool']for z in r['calls']],'missing workbench call')
            for call in inv:seen(call,allow,tools,summary)
    return dict(batch=b,requests=len(rows),inference_and_selection=dict(tools),controls={},scene=dict(scene),
                checked=dict(summary),receipt=sha(root/'transport.json'),m3=0)
def proof():
    pins=m.check_frozen()
    audit=read('discovery/audit.json')
    allow=set(checked('discovery/tools.json',audit['tools']))-set(audit['blocked'])
    require(not any(any(k in t.lower()for k in m.M3)for t in allow),'unapproved M3 tool')
    daily=read('../workbench/deployment.json')['services']['scene_review']['tools']
    require(set(daily)==SCENE and len(daily)==4,'daily controls changed')
    result={};total=Counter();receipts={}
    partial='--available'in sys.argv
    for mode in (*CORE,*WORDS,*CACHED):
        if partial and not report(mode):continue
        receipts[mode]=local(mode)
        item=m.inspect(mode,'runs' if mode=='check'else 'panels',allow,pins['jobs'])if mode in CORE else other(mode,allow)
        result[mode]=item
        require(receipts[mode]['batch']==item['batch'],'different endpoint')
        total.update(requests=item['requests'],m3=item['m3'],**{k:sum(item[k].values()) for k in ('inference_and_selection','controls','scene')})
        total.update(item['checked'])
    total['calls']=sum(total[k] for k in ('inference_and_selection','controls','scene'))
    require(len({x['batch'] for x in receipts.values()})==len(receipts) and not total['m3'],'duplicated batch or M3 call')
    f=HERE/('audit_partial.json' if partial else 'audit_end.json')
    output=dict(batches=result,total=dict(total),daily=sorted(daily),receipts=receipts,active_tools=len(allow),pins=pins['unique_files'])
    f.write_text(json.dumps(output,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
    print('completed receipts',len(receipts),'m3',total['m3'],'tool calls',total['calls'],'requests',total['requests'])
    return output
def visible():
    # Resolve the project from this installation, without storing a user's project id.
    projects=[p for p in ui.request('/api/projects') if p['rootPath']==str(ui.PROJ)]
    require(len(projects)==1,'ambiguous RSPi project')
    project_id=projects[0]['id']
    root='/api/projects/'+project_id+'/tasks'
    status={item['taskId']:item['status']for item in ui.request(root)}
    seen_project=next(p for p in ui.request('/api/projects')if p['id']==project_id)
    require(seen_project['rootPath']==str(ui.PROJ) and seen_project['name']=='Scene C 变化监测工作台','wrong project')
    jobs={};n=0
    partial='--available'in sys.argv
    for mode in (*CORE,*WORDS,*CACHED,*FINAL):
        if partial and not report(mode):continue
        rec=local(mode);task=rec['task']
        require(status[task]=='done','missing status')
        manifest=ui.request(root+'/'+task)['manifest']
        pub=read(report(mode)[1]/'report/published.json')
        require(manifest['report']['path']==str(Path(pub['report']).relative_to(ui.PROJ)),'remote report mismatch')
        paths={item['localPath']for item in manifest['assets']}
        outputs={}
        for file in [pub['report'],*pub['files']]:
            p=Path(file);name=str(p.relative_to(ui.PROJ))
            require(name in paths or file==pub['report'],'invisible asset')
            binary=ui.request('/api/files/'+project_id+'/'+quote(name),True)
            require(binary==p.read_bytes(),'browser content differs')
            outputs[p.name]=hashlib.sha256(binary).hexdigest()
        require(outputs['report.md']==rec['report'],'published text mismatch')
        jobs[mode]=dict(rec,digests=outputs)
        n+=len(outputs)
    require(len(jobs)==len({v['task']for v in jobs.values()}),'duplicate native task')
    f=HERE/('visible_partial.json' if partial else 'visible_end.json')
    data=dict(utc=datetime.now(timezone.utc).isoformat(),project=project_id,reports=jobs,files=n)
    f.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    print(len(jobs),'local RSPi reports,',n,'file reads verified')
if __name__=='__main__':
    if '--web'in sys.argv:visible()
    else:proof()
