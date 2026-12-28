"""Extra human review order only. Never delay an initial alert. No label is used for ranking."""
from adjudicate import *
from compare import fivedf
import csv,json,hashlib
sys.path.insert(0,str(W))
from agent_framework.alert_inbox import ReviewItem,review_order
hash256=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
def snapshots():
 for s in P('order.pins').read_text().splitlines():
  pin,n=s.split(maxsplit=1);assert hash256(n)==pin
 locked=read(root/'acceptance_locked.json')
 assert locked['threshold']==4
 for stage in ['known','blind']:
  previous=pd.read_csv(f'fixed_{stage}.csv')
  active=pd.read_csv(f'approved_{stage}.csv')
  for name in ('area','id','split','level'):
   assert np.array_equal(previous[name],active[name])
  assert (active.minimum==4).all()and active.hold.sum()==0
  assert (active.mark==previous['hold']+previous.mark).all()
 x=amass('approved_known','approved_blind')
 v=x[x.split.isin(held)].copy().reset_index(drop=True)
 v['total']=65536
 v['tool']=np.where(v.domain=='road','rs_mci_detect_roads','rs_forestchat_detect_forest_changes')
 v['alarm']=(v.area>0)&(v.area<v.total)
 v['trees']=v.alarm&(v.domain!='road')
 v['uncertain']=v['mark']==1
 v['tn']=v.total-v.tp-v.fp-v.fn
 v['task']=np.where(v.domain=='road','T02','T05')
 u=pd.read_csv('decision_eval.csv',dtype={'parent':str})
 a=pd.read_csv(V/'approved_known-proof.csv')
 assert np.array_equal(a.visible_candidate,a.first_alert)
 data=a.set_index('id').loc[u.id]
 assert np.array_equal(data.area,u.area)
 assert np.array_equal(data.first_alert,u.alarm)
 u['uncertain']=data.lane.eq('flag_as_uncertain').to_numpy()
 u['task']=data.task.to_numpy()
 for t in (u,v):
  assert ((t.tp+t.fp)==t.area).all() and ((t.fn+t.tp==0)&t.alarm==t.bad).all()
  assert (t.hit==(t.tp>0)).all()
  assert not (t.uncertain&~t.alarm).any()
  assert (t.tp+t.fp+t.fn+t.tn==t.total).all()
 return u,v

def queues(t):
 idx=t.index[t.alarm].to_numpy()
 # Sorting is independent of the experimental source, label, ID, filename and task.
 product=[ReviewItem(bool(t.uncertain[i]),int(t.area[i]),int(t.total[i])) for i in idx]
 rank=idx[review_order(product)]
 assert np.array_equal(np.sort(rank),idx)
 fields={'flag_area':rank,
         'area':idx[np.argsort((t.area/t.total).to_numpy()[idx],kind='stable')],
         'forest_area':t[t.trees].sort_values('area',kind='stable').index.to_numpy()}
 if 'learned_rank' in t:
  for key in ['learned','smallest','forest_area','eyes']:
   x=t[key+'_rank']
   fields['old_'+key]=t[x.notna()].sort_values(key+'_rank').index.to_numpy()
 for k,arr in fields.items():
  assert len(arr)==len(set(arr))and t.alarm.loc[arr].all(),k
 return fields

def scalar(t):
 count=len(t)
 f=int(t.bad.sum())
 return dict(n=count,found=f,found_pixels=int(t.fp[t.bad].sum()),nonempty=count-f,hits=int(t.hit.sum()),
             tp=int(t.tp.sum()),no_overlap=count-f-int(t.hit.sum()),yield_pct=f*100/count)

def draw(t,n=5000):
 rng=np.random.default_rng(449703);w=np.zeros((n,len(t)),np.int16)
 for d,q in t.groupby('domain'):
  u,idx=np.unique(q.parent.to_numpy(),return_inverse=True);m=len(u)
  w[:,q.index]=rng.multinomial(m,np.full(m,1/m),size=n)[:,idx]
 assert (w.sum(1)==len(t)).all()
 return w

def by_budget(t,w,order,b):
 # Re-rank every resampled cohort including all members of each retained parent.
 projected=w[:,order]
 cum=np.cumsum(projected,axis=1,dtype=np.int16)
 kept=np.clip(projected-np.maximum(cum-b,0),0,None)
 use=(kept.sum(axis=1)==b)
 vals=kept @ t.bad.to_numpy(dtype=np.int16)[order]
 return np.where(use,vals,np.nan)

def interval(x):
 return [round(float(v),5)for v in np.nanpercentile(x,[2.5,50,97.5])]

def study(t,name):
 q=queues(t)
 base=t[t.alarm]
 flags=t[t.uncertain]
 opt=t[t.alarm & ~t.uncertain]
 assert set(q['flag_area'][:len(flags)])==set(flags.index)
 w=draw(t)
 tab=[];ci={};combined=[]
 nbad=int(t.bad.sum())
 def count(col):return w @ col.to_numpy(dtype=np.int16)
 nf=count(t.uncertain);nj=count(t.uncertain&t.bad)
 capacity=len(flags)
 for b in sorted(set([48,96,154,193,256,289,capacity])):
  for method,order in q.items():
   if b>len(order):continue
   z=t.loc[order[:b]]
   vals=scalar(z)
   tab.append(dict(cohort=name,method=method,**vals,recall_pct=100*vals['found']/nbad))
  v=scalar(base)
  tab.append(dict(cohort=name,method='random_expectation',**{k:(b if k=='n'else x if k=='yield_pct'else x*b/len(base)) for k,x in v.items()},recall_pct=b*100/len(base)))
  if b==96 or b==capacity:
   diffs={k:by_budget(t,w,x,b)for k,x in q.items()}
   a=diffs['flag_area']
   ci[str(b)]={'yield':interval(a*100/b),'found':interval(a),'delta':{k:interval(a-x)for k,x in diffs.items()if k!='flag_area'},
                'valid':{k:int(np.isfinite(x).sum())for k,x in diffs.items()}}
 df=pd.DataFrame(tab)
 df.to_csv(f'priority_{name}.csv',index=False)
 for j in q['flag_area']:
  combined.append(dict(id=t.id[j],source=name,rank=len(combined)+1,area=int(t.area[j]),
   total=int(t.total[j]),task=t.task[j],flag=bool(t.uncertain[j])))
 with open(f'queue_{name}.json','w')as f:json.dump(combined,f,separators=(',',':'))
 print(name,df[df.n==96][['method','n','found','hits','no_overlap','found_pixels']].round(2).to_string(index=False))
 print(name,ci['96'])
 summary=dict(total=len(t),families=t.groupby(['domain','parent']).ngroups,candidates=scalar(base),flagged=scalar(flags),plain=scalar(opt),
  all_bad=nbad,pairs_hit=int(t.hit.sum()),empty=int((t.fn+t.tp==0).sum()),marked_ci=interval(nj/nf*100),
  coverage_ci=interval(nj/count(t.bad)*100),budgets=ci,held=0)
 print(name,summary['flagged'],summary['marked_ci'])
 print('remaining',summary['plain'])
 return summary
if __name__=='__main__':
 u,v=snapshots()
 old=study(u,'old');extra=study(v,'extra')
 with open('priority_summary.json','w')as f:json.dump({'old':old,'extra':extra},f,indent=1)
 print('pre split',fivedf(u)[0].mean())
