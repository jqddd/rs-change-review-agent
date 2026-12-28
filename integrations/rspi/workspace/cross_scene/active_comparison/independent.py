"""Recompute numeric results from anonymous CSVs only. Standard Python 3.9+, offline."""
import sys,csv,hashlib,json,statistics,math
from pathlib import Path
from collections import Counter,defaultdict
P=Path(__file__).resolve().parent
SOURCES={'land256':'T03','land512':'T03','forest':'T05','forest480':'T05','crop':'T06','road':'T02','semantic':'T04'}
FIXED=tuple('fixed_%02d'%i for i in range(1,13))
METHODS=(*FIXED,'tiny','strict_vote','tie_vote','table_cf','table_bifa')
def require(x,why):
    if not x:raise ValueError(why)
def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def numbers(row):return tuple(int(row[f])for f in ('tp','fp','fn','tn'))
def f1(vec):
    a,b,c,d=vec
    return 2*a/(2*a+b+c) if a+c else None
def add(vecs):
    s=[0,0,0,0]
    for v in vecs:
        for i,x in enumerate(v):s[i]+=x
    return s
def mean(x):
    values=list(x)
    return statistics.mean(values)if values and None not in values else None
def close(x,y):
    require(x==y or None not in (x,y)and math.isclose(x,y,abs_tol=1e-12,rel_tol=1e-12),'score mismatch')
def equal_task(rows,method):
    pooled=defaultdict(list)
    for text,vars in rows:pooled[text].append(vars[method])
    by=defaultdict(list)
    for d,vals in pooled.items():by[SOURCES[d]].append(f1(add(vals)))
    if len(by)<5:return None
    return mean(mean(source)for source in by.values())
def check(p,phase):
    fresh=phase=='fresh'
    decisions=list(table(p/'dispatch.csv'))
    support=defaultdict(dict)
    sets=defaultdict(dict)
    arms=['assisted','base' if fresh else 'separate_rules','rules']
    ref= json.loads((p/'summary.json').read_bytes())
    n=966 if fresh else 1087
    for r in decisions:
        a=r['arm'];i=int(r['position'])
        require(i not in sets[a] and 1<=i<=n,'unexpected position')
        sets[a][i]=r
    require(set(sets)==set(arms) and all(len(g)==n for g in sets.values()),'incomplete runs')
    primary=sets['assisted']
    for i,r in primary.items():
        require(all(all(r[k]==sets[a][i][k]for k in ('domain','target','phrase'))for a in arms),'inputs mismatch')
    changes=sum(primary[i]['target']!=primary[i-1]['target']for i in range(2,n+1))
    require(changes==ref['changes']==(713 if fresh else 882),'different shuffle')
    print(phase,n,'queries,',changes,'task switches')
    for a in arms:
        z=sets[a]
        correct=sum(int(v['complete_intent'])*int(v['product'])for v in z.values())
        auto=sum(int(v['complete_intent'])*int(v['product'])*int(v['status']=='completed')for v in z.values())
        issued=sum(int(v['product'])for v in z.values())
        wrong=issued-correct
        questions=defaultdict(list)
        for row in z.values():questions[row['target'],row['phrase']].append(int(row['complete_intent'])*int(row['product']))
        require(len(questions)==(50 if fresh else 41),'unexpected wording')
        t=ref['goals'][a]
        require((correct,auto,wrong,n-issued)==(t['delivered'],t['automatic'],t['wrong'],t['no_product']),'queue tally')
        close(mean(mean(v)for v in questions.values()),t['unique_coverage'])
        print(a,'delivered',correct,'auto',auto,'wrong goal',wrong,'no output',n-issued)
    for r in table(p/'binary.csv'):
        i=int(r['position']);method=r['method'];d=primary[i]['domain']
        x=numbers(r)
        require(d in SOURCES and d==r['domain'] and method not in support[i] and min(x)>=0,'bad binary record')
        require(sum(x)==(512 if d in ('crop','land512','semantic')else 256)**2,'shape mismatch')
        support[i][method]=x
    require(set(support)=={i for i in primary if primary[i]['domain']in SOURCES},'missing RGB')
    for i,preds in support.items():
        require(all(j in preds for j in METHODS)and len(set(v[0]+v[2]for v in preds.values()))==1,'missing reference or unstable label')
        for tag in arms:
            require((tag in preds)==(sets[tag][i]['binary']=='1'),'unexpected coverage')
            if tag in preds:require(preds[tag]in [preds[t]for t in FIXED],'mask not among fixed results')
    for tag in arms:
        filtered=[(primary[i]['domain'],q)for i,q in support.items()if tag in q]
        expected=ref['f1'][tag];require(len(filtered)==expected['n'],'support differs')
        one=equal_task(filtered,tag)
        close(one,expected['source_agent'])
        if one is None:continue
        scores={k:equal_task(filtered,k)for k in METHODS}
        best=max(FIXED,key=scores.__getitem__)
        close(scores[best],expected['source_fixed'])
        close(max(scores['table_cf'],scores['table_bifa']),expected['lookup'])
        close(scores['tiny'],expected['tiny'])
        require(best==expected['best'],'different fixed winner')
        print(tag,'common',len(filtered),'macro F1 %.4f%%'%(100*one),'best',best,'%.4f%%'%(100*scores[best]),
            'delta %+.4f pp'%((one-scores[best])*100))
    if not fresh:
        sensor=list(table(p/'sensors.csv'));require(len(sensor)==494*3,'sensors missing')
        for a in arms:
            subset=[r for r in sensor if r['arm']==a]
            require(len(subset)==len({r['position']for r in subset})==494,'incomplete records')
            for d in set(v['domain']for v in subset):
                now=[s for s in subset if s['domain']==d and s['scored']=='1']
                rec=next(r for r in ref['sensors'] if r['arm']==a and r['domain']==d)
                require(len(now)==rec['scored'],'scored count mismatch')
                close(f1(add(numbers(r)for r in now)),rec['own_f1'])
    return len(support)
def run(folder=P):
    digest=json.loads((folder/'SHA256.json').read_bytes())
    for k,h in digest.items():
        f=folder/k
        require(f.resolve().is_relative_to(folder.resolve())and hashlib.sha256(f.read_bytes()).hexdigest()==h,'digest differs')
    require(sum(check(folder/k,k)for k in ('fresh','mixed'))==1559,'different RGB panels')
    print('配对、交付、逐来源计数和宏 F1 复算通过。')
if __name__=='__main__':run()
