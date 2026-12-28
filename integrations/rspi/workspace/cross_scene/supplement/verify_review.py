"""Check the top-k counts from the workbench CSVs and find the full range within tied scores."""
import csv,json,hashlib,statistics
from pathlib import Path
P=Path(__file__).resolve().parent
def rows(p):return csv.DictReader(p.open(encoding='utf-8-sig'))
source=P.parent/'deepseek/dsfresh'
assert hashlib.sha256((P/'ranks.csv').read_bytes()).hexdigest()==json.loads((P/'budgets.json').read_bytes())['rank']
known={v['id']:v for v in rows(source/'counts.csv')if v['method']=='agent'}
ranks={v['id']:v for v in rows(P/'ranks.csv')}
candidate={v['id'] for v in rows(source/'requests.csv') if v['arm']=='agent'and v['status']=='completed'}
assert len(ranks)==len(known)==966
for k in ranks:
    assert int(ranks[k]['area'])==int(known[k]['tp'])+int(known[k]['fp'])
hit={k for k in candidate if int(known[k]['tp'])>0}
empty={k for k in candidate if int(known[k]['tp'])+int(known[k]['fn'])==0}
def bounds(method,n):
    score={k:float(ranks[k]['risk']) if method=='learned' else -float(ranks[k]['ratio']) for k in candidate}
    bar=sorted(score.values(),reverse=True)[n-1]
    sure={k for k in candidate if score[k]>bar}
    tied={k for k in candidate if score[k]==bar}
    slots=n-len(sure)
    m=len(tied&empty);base=len(sure&empty)
    return dict(low=base+max(0,slots-len(tied)+m),high=base+min(m,slots),
                expected=base+slots*m/len(tied),tied=len(tied),slots=slots)
out={}
for r in rows(P/'budgets.csv'):
    method=r['method']
    n=int(r['extra'])
    if not n:continue
    if method=='random':
        assert abs(float(r["empty_deferred"])-len(empty)*n/len(candidate))<1e-10
        continue
    selected={k for k in candidate if int(ranks[k][method])<=n}
    assert len(selected)==n
    for group,attr in [(empty,'empty'),(hit,'matched')]:
        assert len(group&selected)==int(r[attr+'_deferred']) and len(group-selected)==int(r[attr+'_automatic'])
    rec=bounds(method,n)
    assert rec["low"]<=len(empty&selected)<=rec['high']
    out[method+'-'+str(n)]=rec
    print(method,n,rec['low'],round(rec['expected'],1),rec['high'])
(P/'ties.json').write_text(json.dumps(out,indent=2)+'\n')
