from base import *
from sklearn.metrics import roc_auc_score
METHODS=('learned','smallest','forest_area','forest_largest','shape','eyes','logit','aux')
BUDGET=[0,48,96,154,193,256,289,343]
def evaldata():
 cfg=read('train.json')
 assert cfg['score_sha']==sha('eval_order.csv')
 z=oldorder();ref=original('eval');metrics=ref.query("method=='agent'")[['id','domain','parent','tp','fp','fn','tn']]
 u=z.merge(metrics,on='id',validate='1:1').merge(pd.read_csv('eval_order.csv'),on='id',how='left',validate='1:1')
 assert len(z)==len(u)==966 and np.array_equal(u.area,u.tp+u.fp)
 u['empty']=(u.tp+u.fn)==0;u['hit']=u.tp>0
 u['alarm']=(u.status=='completed')&(u.area>0);u['bad']=u['empty'] & u.alarm;u['trees']=(u.tool==FC)&u.alarm
 u['family']=u.domain+';'+u.parent
 assert u.trees.sum()==343 and u.alarm.sum()==827 and u.bad.sum()==175 and u['empty'].sum()==313
 assert ((~u.alarm)&(u.area>0)).sum()==0
 assert np.array_equal(u.trees,~u.eyes.isna())
 assert (u.s_npix[u.trees]==u.area[u.trees]).all()
 for m in METHODS:
  if m in ['learned','smallest']:continue
  col,direc=('s_npix',True) if m=='forest_area'else ('s_max',True)if m=='forest_largest'else(m,False)
  ids=u[u.trees].sort_values([col,'tie'],ascending=[direc,True],kind='stable').index
  u.loc[ids,m+'_rank']=np.arange(1,len(ids)+1)
 for method in ['learned','smallest']:u[method+'_rank']=u[method]
 return u,cfg
def summarize(u,select):
 v=u.loc[select];r=u[~select];assert v.alarm.all()
 return dict(k=len(v),retained_auto=len(r[r.alarm]),total_review=139+len(v),
     moved_empty=v.bad.sum(),remain_empty=r.bad.sum(),remain_empty_rate=r.bad.sum()/313,
     moved_nonempty=(~v.emptyflag).sum(),moved_hit=v.hit.sum(),moved_positive_nohit=((~v.emptyflag)&(~v.hit)).sum(),
     moved_tp=v.tp.sum(),remain_tp=r.tp.sum(),kept_tp=r.tp.sum()/u.tp.sum(),kept_hits=r.hit.sum()/u.hit.sum(),
     moved_emptypix=v.loc[v.bad,'fp'].sum(),remain_emptypix=r.loc[r.bad,'fp'].sum(),
     remain_empty_forest=(r.trees&r.bad).sum(),moved_hit_fc=(v.trees&v.hit).sum(),moved_hit_source30=(v.domain=='forest480').sum(),
     forest_hits_keep=1-(v.trees&v.hit).sum()/(u.trees&u.hit).sum(),
     forest_tp_keep=1-v.loc[v.trees,'tp'].sum()/u.loc[u.trees,'tp'].sum(),
     first_hit_r=(r.hit.sum()/r.alarm.sum()if r.alarm.sum()else 0))
def s_stat(s):
 return pd.Series(dict(n=len(s),empty=s.emptyflag.sum(),bad=s.bad.sum(),hit=s.hit.sum(),tp=s.tp.sum(),fp=s.fp.sum(),f1=report(s[['tp','fp','fn']].sum()))) if len(s) else None
def score():
 u,conf=evaldata()
 # avoid attribute name collisions
 u['emptyflag']=u['empty'];u.drop('empty',axis='columns',inplace=True)
 print('data',len(u),u.hit.sum(),u.tp.sum())
 groups=[u,u.loc[u.tool==FC],u[u.domain=='forest'],u[u.domain=='forest480']]
 print(pd.DataFrame([s_stat(s)for s in groups]).to_string())
 out=[];thres=[]
 for m in METHODS:
  q=u[u.trees]
  auc=roc_auc_score(q.emptyflag,-q[m+'_rank'])
  for b in BUDGET:
   sel=u[m+'_rank']<=b
   out.append(dict(method=m,budget=b,auc=auc,**summarize(u,sel)))
  if m not in conf['models']:continue
  for purpose in ('safe95','empty05','guard'):
   cut=conf['models'][m][purpose];sel=u.trees&(u[m]>=cut)
   thres.append(dict(method=m,purpose=purpose,cut=cut,**summarize(u,sel)))
 for target,file in [(out,'orders.csv'),(thres,'gates.csv')]:
  tab=pd.DataFrame(target)
  cols=['method','k','remain_empty','moved_hit','moved_tp','forest_tp_keep','forest_hits_keep','remain_emptypix','moved_hit_source30']
  if file=='orders.csv':s=tab[tab.budget.isin([96,193,289])].sort_values(['budget','remain_empty']);cols.append('auc')
  else:s=tab;cols.insert(1,'purpose')
  print(file,s[cols].round(4).to_string(index=False))
  tab.to_csv(file,index=False)
 u.to_csv('decision_eval.csv',index=False)
if __name__=='__main__':score()
