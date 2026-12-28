"""Run the prior tool-and-area sorter on the extra batch without refitting or writing upstream."""
import hashlib,os,sys,json,csv
from pathlib import Path as P
D=P(os.environ["D"]);F=P(os.environ["FF"]);SUP=D/"supplement"
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def read(p):return json.loads(P(p).read_bytes())
def rows(p):
 with P(p).open(encoding='utf-8-sig')as src:return list(csv.DictReader(src))
def check():
 ref=read(SUP/'ranking.json')
 assert ref['prior']==sha(SUP/'prior.json')=='fd98a8567162aaaf36d6865d36cd46ab015489b207b5dc5d6e68cfa9c3950444'
 assert ref['script']==sha(SUP/'rank.py')=='5c261a4f31303c11e5eec334bc457e24557e892abf9e112f7222ed9582836dcc'
 assert ref['rank']==sha(SUP/'ranks.csv')
def rank_pairs(data):
 check()
 sys.path.insert(0,str(SUP))
 import rank
 assert P(rank.__file__).resolve()==SUP/'rank.py'
 prior=read(SUP/'prior.json')
 def pair_key(item):
  k,method,area,n=item
  b=rank.binning(int(area),int(n))
  risk=prior[method][str(b)]['risk']
  tie=hashlib.sha256(('mac-review-priority-2026-12-24/'+k).encode()).hexdigest()
  return -risk,tie
 return [t[0]for t in sorted(data,key=pair_key)]
def derive():
 old=[(t['id'],t['tool'],int(t['area']),int(t['total']))for t in rows(SUP/'ranks.csv')if t['status']=='completed'and int(t['area'])>0]
 order=rank_pairs(old)
 archived=[q['id']for q in sorted([p for p in rows(SUP/'ranks.csv')if p['learned']],key=lambda r:int(r['learned']))]
 assert archived==order and len(order)==827
 app=rows(F/'approved_blind.csv')
 assert sha(F/'approved_blind.csv')==read(F/'approved_blind.json')['output_sha']
 fields=[(q['id'],'rs_mci_detect_roads'if q['domain']=='road'else'rs_forestchat_detect_forest_changes',int(q['area']),65536)
         for q in app if 0<int(q['area'])<65536]
 extra=rank_pairs(fields)
 assert len(extra)==len(set(extra))==781
 nd=F/'prior_extra_order.json'
 assignments=dict(old=order,extra=extra,prior=sha(SUP/'prior.json'),script=sha(SUP/'rank.py'),new_inputs=sha(F/'approved_blind.csv'))
 if not nd.exists():
  with nd.open("x")as out:json.dump(assignments,out,indent=1)
 assert read(nd)==assignments
 print("matched 827 original ranks and generated 781 using the same archived prior",sha(nd))
def replay(t):
 check()
 ids=read(F/'prior_extra_order.json')['extra']
 mapping=dict(zip(t.id,t.index))
 import numpy as np
 indices=np.array([mapping[k]for k in ids],dtype=int)
 assert set(indices)==set(t.index[t.alarm])
 return indices
def grade():
 import numpy as np,pandas as pd
 from ranked_approval import snapshots,queues,draw,interval,by_budget
 u,v=snapshots()
 info={}
 for kind,t in [('old',u),('extra',v)]:
  q=queues(t)
  if kind=='extra':q['old_learned']=replay(t)
  else:assert list(t.id[q['old_learned']])==read(F/'prior_extra_order.json')['old']
  order=q['old_learned'];active=q['flag_area']
  w=draw(t)
  def count(o,b):
   y=t.loc[o[:b]]
   return dict(cohort=kind,method='old_learned',n=b,found=int(y.bad.sum()),found_pixels=int(y.fp[y.bad].sum()),
     nonempty=int((~y.bad).sum()),hits=int(y.hit.sum()),tp=int(y.tp.sum()),no_overlap=int((~y.hit&~y.bad).sum()),
     yield_pct=float(100*y.bad.mean()),recall_pct=float(y.bad.sum()*100/t.bad.sum()))
  def pixels(o,b):
   x=w[:,o];c=x.cumsum(axis=1,dtype=np.int16)
   z=np.clip(x-np.maximum(c-b,0),0,None)
   return np.where(z.sum(1)==b,z @ np.where(t.bad,t.fp,0).astype(float)[o],np.nan)
  def cost(o,n):
   return int(np.flatnonzero(t.bad.to_numpy()[o])[n-1])+1
  observations=[count(order,b)for b in sorted(set([48,96,154,193,256,289,int(t.uncertain.sum())]))]
  deltas=by_budget(t,w,active,96)-by_budget(t,w,order,96)
  approx=pixels(active,96)-pixels(order,96)
  summary=dict(rows=observations,cost_to_70=[cost(active,70),cost(order,70)],
   cost_to_154=[cost(active,154),cost(order,154)],delta_ci=interval(deltas),pixel_ci=interval(approx),
   n_by_budget={str(b):[int(t.bad.loc[o[:b]].sum())for o in (active,order,q['area'])]for b in (48,96,154,193,256,289)})
  if kind=='old':assert summary['cost_to_70']==[76,96]and summary['delta_ci']==read(F/'priority_summary.json')['old']['budgets']['96']['delta']['old_learned']
  info[kind]=summary
  print(kind,{k:v for k,v in summary.items()if k!='rows'},observations[1 if kind=='extra'else 2])
  if kind=='extra':
   with (F/'extra_prior_control.csv').open("w")as dest:
    out=csv.DictWriter(dest,fieldnames=list(observations[0]));out.writeheader();out.writerows(observations)
 check()
 (F/'prior_checks.json').write_text(json.dumps(info,indent=1))
if __name__=='__main__':dict(order=derive,grade=grade)[sys.argv[1]]()
