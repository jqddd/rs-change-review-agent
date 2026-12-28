"""Learn risk ranking on archived development data only. Score without opening the new evaluation masks."""
from base import *
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
exps=['shape','eyes','logit','aux']
def features(a,mode):
 prefixes={'shape':('s_',),'eyes':('s_','v_'),'aux':('s_','v_','a_'),'logit':('s_','v_')}[mode]
 return sorted([q for q in a if q.startswith(prefixes)])
def model(mode):
 if mode=='logit':return make_pipeline(StandardScaler(),LogisticRegression(C=.10,max_iter=2000,solver='lbfgs'))
 return ExtraTreesClassifier(n_estimators=320,min_samples_leaf=5,max_features='sqrt',max_depth=10,random_state=20261226,n_jobs=1)
def train(z0):
 z=z0[z0.s_npix>0].copy().reset_index(drop=True)
 dev=z[z.split=='dev'].copy().reset_index(drop=True)
 # Only the earlier round is used at this point.
 g=original('dev').query("method=='agent' and domain=='forest'")
 assert len(g)==332
 empty_full=int(((g.tp+g.fn)==0).sum())
 dev=dev.merge(g[['id','tp','fp','fn','parent']],on='id',validate='1:1')
 assert np.array_equal(dev.s_npix,dev.tp+dev.fp)
 y=((dev.tp+dev.fn)==0).astype('uint8')
 ev=z[z.split=='eval'].copy().reset_index(drop=True)
 assert len(ev)==343 and len(dev)==326 and (ev.status=='completed').all()
 gfold=GroupKFold(5)
 summ={'train':len(dev),'nempty_orig':empty_full,'nempty_alert':int(y.sum()),'models':{},'code':sha(__file__),'features':sha('features.csv')}
 for mode in exps:
  f=features(dev,mode)
  c=model(mode)
  oof=np.zeros(len(dev),float)
  for train,val in gfold.split(dev,y,dev.parent):
   assert not (set(dev.parent.iloc[train])&set(dev.parent.iloc[val]))
   c.fit(dev.loc[train,f],y.iloc[train]);oof[val]=c.predict_proba(dev.loc[val,f])[:,1]
  dev[mode]=oof
  auc=roc_auc_score(y,oof)
  # score < cutoff -> a clear automatic alert. At risk equal to cutoff the record is put on hold.
  ties=np.unique(oof)
  def ok(t):
   take=oof<t
   return (dev.tp[take]>0).sum()>=(dev.tp>0).sum()*.95 and dev.tp[take].sum()>=dev.tp.sum()*.95
  limit_hits=min(np.nextafter(t,np.inf)for t in ties if ok(np.nextafter(t,np.inf)))
  limit_empty=max(t for t in ties if y[oof<t].sum()<=.05*empty_full)
  guard=np.nextafter(oof[dev.tp>0].max(),np.inf)
  c.fit(dev[f],y)
  ev[mode]=c.predict_proba(ev[f])[:,1]
  imp=sorted(zip(f,c.feature_importances_),key=lambda v:-v[1])[:10] if mode!='logit'else []
  summ['models'][mode]=dict(n=len(f),auc=auc,safe95=limit_hits,empty05=limit_empty,guard=guard,top=imp)
  print(mode,len(f),round(auc,4),{k:round(float(v),4) for k,v in summ['models'][mode].items() if k in ['safe95','empty05','guard']},flush=True)
 dev[['id','parent','tp','fp','fn']+exps].to_csv('dev_oof.csv',index=False)
 ev[['id','s_npix','s_max']+exps].to_csv('eval_order.csv',index=False)
 summ['score_sha']=sha('eval_order.csv');summ['oof_sha']=sha('dev_oof.csv')
 save(summ,'train.json')
if __name__=='__main__':train(pd.read_csv(root/'features.csv'))
