"""Bind 72 additional Chinese phrasings to the original 24 local examples before running."""
from pathlib import Path
import sys,re,json,csv,hashlib,os
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent
D=HERE.parent
S=D.parent/'source'
W=D.parent/'workbench'
EXAMPLES=D/'protocol/missions'
BLOCKS={'plain':'技术要求','informal':'业务口语','context':'带背景的需求'}
ARM={'rules':'关键词'}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def doc(p):return json.loads(p.read_bytes())
def check(cond,text):
    if not cond:raise ValueError(text)
def exact(p,d):
    if p.exists():check(doc(p)==d,'drift in '+p.name)
    else:
        with p.open('x')as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n')
def features():
    prev=doc(EXAMPLES/'sealed.json')
    for f in ('requests','answers'):check(digest(EXAMPLES/(f+'.json'))==prev[f],'changed original')
    approved=doc(EXAMPLES/'requests.json')
    gold=doc(EXAMPLES/'answers.json')
    index={k:v for k,v in approved.items() if v['group'] in ('primary','guard')}
    check(len(index)==24 and len({gold[k]['task']for k in index if index[k]['group']=='primary'})==18,'missing task')
    used=set(v['question']for v in approved.values())
    for f in ['nextmix','nextagent']:
        used.update(v['question'] for v in doc(D/'protocol'/(f+'.entries.json')).values())
    rows=list(csv.reader((HERE/'questions.tsv').open(),delimiter='\t'))
    check(len(rows)==24 and all(len(r)==4 for r in rows) and set(index)=={r[0]for r in rows},'unexpected question set')
    items={b:[] for b in BLOCKS}
    for line in rows:
        k=line[0]
        for b,q in zip(BLOCKS,line[1:],strict=True):
            check(6<=len(q)<=160 and q not in used and not re.search('T[0-9]+|/|P[a-f0-9]{9}|rs_|dataset|LEVIR|CLCD|WHU|Kuro|DSIFN|OSCD|Maxar',q),'unexpected wording '+k)
            used.add(q)
            items[b].append(dict(key=k,question=q))
    for b,examples in items.items():
        examples.sort(key=lambda i:hashlib.sha256(('rspi-18-workbench-v1/'+b+'/'+i['key']).encode()).digest())
        exact(HERE/(b+'.json'),examples)
    return items
def verify():
    lock=doc(HERE/'lock.json')
    for p,h in lock['files'].items():check(digest(Path(p))==h,'changed file '+Path(p).name)
    return lock
def seal():
    features()
    paths=[HERE/(b+'.json')for b in BLOCKS]+[HERE/p for p in ('PLAN.md','questions.tsv','phrases_catalog.py','gate.py','driver.mjs','verify.py','host.mjs','web.mjs')]
    paths+=[EXAMPLES/(f+'.json') for f in ('requests','answers','sealed')]
    paths+=[D/p for p in ('report.py','setup_tools.py','monitor_publish.py','release/endpoint.json','release/workbench.json','memory_control/bounded.py','memory_control/mac_pressure.py','memory_control/release.json')]
    paths+=[W/'agent/extensions/rs-phrasing.ts',W/'agent/mcp.json']
    paths+=[S/'mcp_services/cross_scene'/p for p in ('pipeline.py','router.py','gateway.py')]
    t=HERE/'lock.json'
    stamp=doc(t)['utc']if t.exists()else datetime.now(timezone.utc).isoformat()
    records=dict(utc=stamp,files={str(p):digest(p)for p in paths},jobs={a+'-'+b:dict(arm=a,block=b,n=24)for a in ARM for b in BLOCKS})
    exact(t,records);verify()
    print('phrasing, fixed sequence',len(records['files']),'files',digest(t))
if __name__=='__main__':
    if '--prepare' in sys.argv:print({k:len(v)for k,v in features().items()})
    else:seal()
