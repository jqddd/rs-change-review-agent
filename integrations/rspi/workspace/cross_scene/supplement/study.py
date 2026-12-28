from pathlib import Path
from collections import defaultdict,Counter
from statistics import fmean,median
import hashlib,json,csv,sys,os
HERE=Path(__file__).resolve().parent
D=HERE.parent
sys.path.insert(0,str(D))
import confirm_math as cm
LOCK="0948e3eda446791b308e7af470106ed73471fd690b610b8b0f02b79b752b000c"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def data(p):return json.loads(Path(p).read_bytes())
def stamp(p):
    stamp=data(HERE/'inputs.json')['files'][os.path.relpath(p,HERE)]
    assert sha(p)==stamp
    return p
def write(name,obj):
    p=HERE/name
    content=json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2)+'\n'
    if p.exists():assert p.read_text()==content,p.name
    else:p.write_text(content)
def logcsv(name,records):
    import io
    content=io.StringIO(newline='')
    out=csv.DictWriter(content,fieldnames=records[0].keys())
    out.writeheader();out.writerows(records)
    p=HERE/name
    raw=content.getvalue().encode('utf-8-sig')
    if p.exists():assert p.read_bytes()==raw
    else:p.write_bytes(raw)
assert sha(HERE/'inputs.json')==LOCK
stamp(HERE/'PLAN.md');stamp(D/'confirm_math.py')
FRESH=D/'deepseek/dsfresh'
OLD=D/'confirmation/development'
def counts(folder):
    stamp(folder/'counts.csv')
    return cm.parse(folder)
def scenario():
    import itertools
    samples=counts(FRESH)
    stages=cm.domain_order(samples)
    targets=cm.PRIORITY
    assert len(samples)==966 and len(targets)==5 and len(stages)==7
    tiny=stamp(D/'specialist/counts.csv')
    done=set()
    for r in cm.read(tiny.parent,tiny.name):
        if r['panel']!='fresh':continue
        k=r['id'];s=samples[k]
        assert k not in done and s['domain']==r['domain'] and s['parent']==r['parent']
        t=tuple(map(int,r['tiny'].split('/')))
        assert sum(t)==s['side']**2 and t[0]+t[2]==s['pos']
        assert all(tuple(map(int,r[m].split('/')))==s['masks'][m] for m in cm.BASE)
        done.add(k);s['masks']['tiny']=t
    assert done==set(samples)
    methods=['agent','tiny',*cm.FIXED]
    values={m:cm.describe(list(samples.values()),stages,m)['by_goal'] for m in methods}
    rows=[]
    for q in itertools.combinations(range(14),4):
        weights=tuple(b-a-1 for a,b in zip((-1,*q),(*q,14)))
        assert len(weights)==5 and sum(weights)==10 and min(weights)>=0
        score={m:sum(r[t]*w/10 for t,w in zip(targets,weights)) for m,r in values.items()}
        strongest=max(cm.BASE,key=score.get)
        vote=max(cm.VOTING,key=score.get)
        fixed=score[strongest]
        gap=score["agent"]-fixed
        rows.append(dict(zip(targets,[n*10 for n in weights]))|dict(positive=sum(n>0 for n in weights),max_share=max(weights)*10,
            best=strongest,best_f1=fixed,margin=gap,outcome='win' if gap>1e-10 else 'loss' if gap< -1e-10 else 'tie',
            vs_vote=score["agent"]-score[vote],vs_lookup=score["agent"]-score["table_bifa"])|score)
    assert len(rows)==1001
    equal=next(r for r in rows if r['max_share']==20)
    ref=data(FRESH/'results.json')['primary']['checks'][0]
    assert abs(equal['agent']-ref['agent'])<1e-10 and equal['best']==ref['best'] and abs(equal['best_f1']-ref['fixed'])<1e-10
    def summarize(g):
        gaps=[v['margin'] for v in g]
        return dict(n=len(g),freq=dict(Counter(v['outcome'] for v in g)),low=min(gaps),high=max(gaps),median=median(gaps),
           equal_lookup=sum(abs(v['vs_lookup'])<1e-10 for v in g),better_vote=sum(v['vs_vote']>1e-10 for v in g),
           best_names=dict(Counter(v['best'] for v in g)))
    summary={'all':summarize(rows),'all_five':summarize([r for r in rows if r['positive']==5]),'balanced':summarize([r for r in rows if r['max_share']<=50]),
             'breadth':{str(b):summarize([r for r in rows if r['positive']==b])for b in range(1,6)}}
    assert summary['all_five']['n']==126
    logcsv('weights.csv',rows)
    write('weights.json',dict(by_goal=values,summary=summary,one_task=[r for r in rows if r['positive']==1],equal=equal,
             sources=LOCK,table=sha(HERE/'weights.csv')))
    for tag in ['all','all_five','balanced']:
        r=summary[tag];print(tag,r['n'],r['freq'],*[round(100*r[z],3)for z in ('low','median','high')],r['equal_lookup'])
if __name__=='__main__':scenario()
