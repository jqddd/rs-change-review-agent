"""Additional descriptive workload and area calculations. No parameters are fitted."""
from ranked_approval import *
def evaluate(t,label):
 rows=[]
 q=queues(t)
 w=draw(t)
 powers=[48,96,int(t.uncertain.sum())]
 def train(v,m):
  # Number of full reviews, including correct detections in front of the kth empty candidate.
  found=np.flatnonzero(t.bad.to_numpy()[v])
  return int(found[m-1])+1 if len(found)>=m else None
 def surface(v,k):
  nw=w[:,v];c=nw.cumsum(axis=1,dtype='int16')
  nn=np.clip(nw-np.maximum(c-k,0),0,None)
  val=nn @ np.where(t.bad,t.fp,0).astype(np.float64)[v]
  return np.where(nn.sum(1)==k,val,np.nan)
 def interval_array(x):
  return [round(float(a),1)for a in np.nanpercentile(x,[2.5,50,97.5])]
 table=[]
 for budget in powers:
  val=surface(q['flag_area'],budget)
  for name,v in q.items():
   a=t.loc[v[:budget]];b=int(a.bad.sum());full=t.bad.sum()
   extra=val-surface(v,budget)
   row=dict(batch=label,n=budget,method=name,available=int(full),found=b,nonempty=budget-b,
           tp_pairs=int(a.hit.sum()),changed_missed=int((~a.hit&~a.bad).sum()),tp=int(a.tp.sum()),
           empty_fp=int(a.fp[a.bad].sum()),collected_pct=float(100*a.fp[a.bad].sum()/t.fp[t.bad].sum()),
           explainable=float(100*b/full),delta95=interval_array(extra),valid=int(np.isfinite(extra).sum()))
   table.append(row)
 for name,v in q.items():
  z={'method':name}
  for target in [20,25,40,50,70,75,80,88,90,100,125,150]:
   z['n_for_'+str(target)]=train(v,target)
  rows.append(z)
 stats={}
 for m,x in t.groupby('domain'):
  a=x[x.uncertain]
  stats[m]=dict(inputs=len(x),parents=x.parent.nunique(),empty=int((x.tp+x.fn==0).sum()),candidates=int(x.alarm.sum()),
           hits=int(x.hit.sum()),false=int(x.bad.sum()),flagged=len(a),flagged_false=int(a.bad.sum()),flag_hit=int(a.hit.sum()),
           false_pixels=int(x.fp[x.bad].sum()),flagged_false_pixels=int(a.fp[a.bad].sum()),tp=int(x.tp.sum()),fp=int(x.fp.sum()),fn=int(x.fn.sum()))
 print(label,pd.DataFrame(rows)[['method','n_for_70','n_for_80','n_for_100']].to_string(index=False))
 print(pd.DataFrame(table).query('n==96')[['method','empty_fp','delta95']].to_string(index=False))
 return dict(work=rows,coverage=table,by_source=stats)
if __name__=='__main__':
 old,extra=snapshots()
 results={k:evaluate(t,k) for k,t in [('old',old),('extra',extra)]}
 P('workload.json').write_text(json.dumps(results,indent=1))
