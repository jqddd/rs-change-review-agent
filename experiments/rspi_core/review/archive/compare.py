from base import *
SOURCES={'forest':'forest','forest480':'forest','land256':'land','land512':'land','crop':'crop','semantic':'semantic','road':'road'}
def fivedf(u):
 s=u.groupby('domain')[['tp','fp','fn']].sum()
 v=2*s.tp/(2*s.tp+s.fp+s.fn)
 return v.groupby(v.index.map(SOURCES)).mean(),v
def measure(x,ref):
 assert x.index.equals(ref.index) and ((x.tp+x.fn)==(ref.tp+ref.fn)).all()
 empty=(x.tp+x.fn)==0;alarm=x.tp+x.fp>0;bad=empty&alarm
 q,d=fivedf(x)
 return dict(empty_pairs=int(bad.sum()),fp_empty=int(x.fp[empty].sum()),fp=int(x.fp.sum()),hit=int((x.tp>0).sum()),lost_true=int(((ref.tp>0)&(x.tp==0)).sum()),missed_nonempty=int(((~empty)&(~alarm)&(ref.tp+ref.fp>0)).sum()),lost_true_pixels=int((ref.tp-x.tp).clip(lower=0).sum()),tp=int(x.tp.sum()),FN=int(x.fn.sum()),macroF1=float(q.mean()),forestF1=float(q['forest']),JL1_F1=float(d['forest']),fc_F1=float(d['forest480']),forest_bad=int((bad&x.domain.isin(['forest','forest480'])).sum()))
def ablate():
 tab=pd.read_csv(K/'tables/cross_all.csv.gz').query("split=='fresh'")
 ref=pd.read_csv('decision_eval.csv').set_index('id')
 ix=ref.index[ref.tool==FC];result=[]
 order=['expert','area16','area64','area256','onepct','intersect','object0','object10','object30','area64_object10']
 for z in order:
  x=ref.copy()
  if z=='onepct':
   sel=(ref.tool==FC)&(ref.area/65536<=.01)
   x.loc[sel,'fn']+=x.loc[sel,'tp']
   x.loc[sel,['tp','fp']]=0
  else:
   block=tab[tab.method==z].set_index('id').loc[ix]
   assert np.array_equal(block.domain,ref.loc[ix,'domain'])
   for c in ['tp','fp','fn']:
    if z=='expert':assert np.array_equal(block[c],ref.loc[ix,c])
    x.loc[ix,c]=block[c]
  result.append(dict(mode=z,**measure(x,ref)))
 t=pd.DataFrame(result);t.to_csv('destructive.csv',index=False)
 print(t[['mode','empty_pairs','fp_empty','lost_true','missed_nonempty','lost_true_pixels','macroF1','forestF1']].round(5).to_string(index=False))
def paired():
 table=pd.read_csv('decision_eval.csv');rng=np.random.default_rng(950123);n=2000
 # sample independent parents with replacement inside each source, then take each parent's full set of tiles
 w=np.zeros((n,len(table)),np.int16)
 for d,t in table.groupby('domain'):
  v,idx=np.unique(t.parent,return_inverse=True);u=len(v)
  w[:,t.index]=rng.multinomial(u,np.ones(u)/u,size=n)[:,idx]
 assert (w.sum(axis=1)==len(table)).all()
 def score(k):
  order=table[table[k+'_rank'].notna()].sort_values(k+'_rank').index
  weights=w[:,order];sel=weights-np.clip(np.cumsum(weights,axis=1)-96,0,weights)
  assert np.all(sel.sum(axis=1)==96)
  return np.stack([sel @ table.loc[order,field].to_numpy(dtype='int64') for field in ['bad','hit','tp']],axis=-1)
 a=score('learned');v=[]
 for variant in ['smallest','forest_area','forest_largest','shape','eyes','logit','aux']:
  delta=score(variant)-a
  for j,k in enumerate(['moved_empty','delayed_hit','delayed_tp']):
   s=delta[:,j];low,median,high=np.percentile(s,[2.5,50,97.5]);v.append(dict(method=variant,measure=k,reps=n,lo=low,mid=median,hi=high,share_positive=(s>0).mean()))
 t=pd.DataFrame(v);t.to_csv('paired.csv',index=False)
 print(t[t.method=='eyes'].to_string(index=False))
if __name__=='__main__':ablate();paired()
