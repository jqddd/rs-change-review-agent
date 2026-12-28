"""Paired scores for the original complete stream and the additional evidence tiers."""
from base import *
from compare import measure
def summarize(v,mask):
 x=v.reset_index(drop=True).copy()
 m=np.asarray(mask,bool);assert len(m)==len(x)
 known=(x.tp+x.fn)>0;first=(x.tp+x.fp)>0;hit=x.tp>0
 assert not np.any(m & ~first)
 def ratio(a,b):return float(a/b)if b else None
 g=x[m];r=x[~m]
 n_empty=int((~known).sum());b=int((~known&first).sum());saved=int((~known&m).sum())
 return dict(n=len(x),empty=n_empty,nonempty=int(known.sum()),alerts=int(first.sum()),false=b,empty_rate=ratio(b,n_empty),hit=int(hit.sum()),hit_all_valid=ratio(hit.sum(),known.sum()),tp=int(x.tp.sum()),fp=int(x.fp.sum()),fn=int(x.fn.sum()),moved=len(g),moved_empty=saved,moved_nonempty=int((known&m).sum()),moved_hits=int((hit&m).sum()),lost_tp=int(g.tp.sum()),moved_badpixels=int(x.loc[m&~known,'fp'].sum()),moved_fp=int(g.fp.sum()),false_left=b-saved,empty_rate_left=ratio(b-saved,n_empty),relative_reduction=ratio(saved,b),hit_left=int((hit&~m).sum()),first_left=int((first&~m).sum()),precision_before=ratio(hit.sum(),first.sum()),precision_after=ratio((hit&~m).sum(),(first&~m).sum()),tp_retained=ratio(r.tp.sum(),x.tp.sum()),f1_before=report(x[['tp','fp','fn']].sum()),f1_alternate=report(pd.Series(dict(tp=r.tp.sum(),fp=r.fp.sum(),fn=x.fn.sum()+g.tp.sum()))))
def complete(v,mask):
 x=pd.read_csv('decision_eval.csv').set_index('id')
 sel=v.set_index('id').copy()
 for k in ['tp','fp','fn']:
  assert np.array_equal(x.loc[sel.index,k],sel[k])
 m=pd.Series(False,index=x.index)
 m.loc[sel.index]=np.asarray(mask,bool)
 assert not np.any((x.status!='completed') &m)
 u=x.copy();u.loc[m,'fn']+=u.loc[m,'tp'];u.loc[m,['tp','fp']]=0
 return {**summarize(x,m),**measure(u,x)}
def intervals(v,mask,group='parent',n=5000,seed=29122026):
 # Cluster bootstrap. Recompute both arms within each fixed source stratum.
 x=v.reset_index(drop=True).copy();x['held']=np.asarray(mask,bool)
 x['cluster']=x.domain.astype(str)+';'+x[group].astype(str)
 rows=[]
 for (d,p),q in x.groupby(['domain','cluster']):
  empty=q.tp+q.fn==0;alarm=q.tp+q.fp>0
  rows.append(dict(domain=d,parent=p,n=len(q),e=empty.sum(),f=(empty&alarm).sum(),m=(q.held&empty).sum(),hh=(q.tp>0).sum(),mm=((q.tp>0)&q.held).sum(),pos=(~empty).sum(),posmove=((~empty)&q.held).sum()))
 a=pd.DataFrame(rows);rng=np.random.default_rng(seed);z=np.zeros((n,8),float)
 for _,g in a.groupby('domain'):
  u=g.drop(columns=['domain','parent']).to_numpy(dtype=float);k=len(u)
  z+=rng.multinomial(k,np.full(k,1./k),size=n)@u
 div=lambda i,j:np.divide(i,j,out=np.full(len(z),np.nan),where=j>0)
 q=lambda a:[float(x)for x in np.nanpercentile(a,[2.5,50,97.5])]if np.isfinite(a).any()else None
 val=dict(samples=n,groups=len(a),groups_with_hit=int((a.hh>0).sum()),groups_moved_hit=int((a.mm>0).sum()),groups_with_pos=int((a.pos>0).sum()),groups_moved_pos=int((a.posmove>0).sum()),orig=q(div(z[:,2],z[:,1])),new=q(div(z[:,2]-z[:,3],z[:,1])),paired_drop=q(div(z[:,3],z[:,1])),relative=q(div(z[:,3],z[:,2])))
 # An upper bound under the independence/exchangeability assumption for positive parent groups, even when zero observed.
 for a,b,c in [('groups_with_hit','groups_moved_hit','zero_upper_hit95'),('groups_with_pos','groups_moved_pos','zero_upper_pos95')]:
  val[c]=float(1-.05**(1/val[a]))if val[a]>0 and val[b]==0 else None
 return val
