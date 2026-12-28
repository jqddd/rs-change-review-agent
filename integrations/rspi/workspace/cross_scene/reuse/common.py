"""File layout and checks specific to this opt-in local RSPi command."""
from pathlib import Path
import sys,os,hashlib,json,re
R=Path(__file__).resolve().parent
D=R.parent
P=D.parent
S=P/'source'
W=P/'workbench'
RUN=R/'runs'
E=R/'evidence'
REG=R/'release.json'
LOCK=R/'guard.json'
JOBS={'reuse-fresh':('dsfresh',966),'reuse-mixed':('dsmix',1087)}
def need(x,s):
    if not x:raise ValueError(s)
def read(p):return json.loads(p.read_bytes())
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def filehash(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ensure(p,h):
    need(filehash(p)==h,'different file '+str(p.name))
    return p
def write(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():need(read(p)==data,'sealed document changed '+str(p.name))
    else:
        with p.open('x',encoding='utf8')as f:json.dump(data,f,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def stamp(files):return {str(f):filehash(f) for f in files}
def key(messages):
    return digest(json.dumps(messages,ensure_ascii=False,sort_keys=True))
def order(job):
    tag,n=JOBS[job]
    cfg=read(D/'protocol'/(tag+'.job.json'))
    entries=read(ensure(D/'protocol'/(tag+'.entries.json'),cfg['entries']))
    need(cfg['mode']=='deepseek' and cfg['variant']=='assisted' and not cfg['fixed'] and cfg['reset_after']==1024,'wrong reference')
    need(len(entries)==n and cfg['order']==sorted(entries,key=lambda k:digest('monitoring-mixed-workbench-v1/'+k)),'order drift')
    return cfg,entries
def checked(job,batch,seal):
    need(job in JOBS and re.fullmatch('[0-9a-f]{16}',batch),'unregistered batch')
    doc=read(ensure(REG,seal));guard=read(ensure(LOCK,doc['guard']))
    for item in (guard['files'],doc['files']):
        for name,h in item.items():ensure(Path(name),h)
    resources=read(D/'memory_control/release.json')
    for name,h in resources['files'].items():ensure(Path(name),h)
    need(not (D/'deepseek/relay.json').exists(),'paid session must be closed')
    need(all(not os.getenv(k) for k in ('DEEPSEEK_API_KEY','OPENAI_API_KEY')),'unexpected provider credentials')
    return doc['jobs'][job],resources['limits']
def use_imports():
    sys.path[:0]=list(map(str,(R,D/'memory_control',D,S)))
