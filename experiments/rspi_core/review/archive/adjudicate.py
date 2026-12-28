"""Per-cohort acceptance gate. Run only after freezing all decision rules.
Absolute fail-on-any-delay. Does not tune model weights or add new thresholds."""
from grade import intervals,summarize,complete
from base import root,read,sha
import os,json,sys,pandas as pd,numpy as np
from pathlib import Path as P
V=P(os.environ['VFY']);W=P(os.environ['WNET'])
held=['unseen','medium_test','road_test']
known=['dev','eval','add','medium_dev','road_old','road_extra']
def full(tag,names):
 status=read(root/(tag+'.json'));p=root/(tag+'.csv')
 assert sha(p)==status['output_sha']
 assert status['policy']==sha(W/'mcp_services/cross_scene/alert_rules.py')
 df=pd.read_csv(p)
 assert df.level.isin([-1,0,1,2,3]).all()
 assert not (df.domain.eq('road')&(df.level>0)).any()
 assert ((df.level>=status['profile'])==df.hold.astype(bool)).all()
 assert ((df.level>=0)&(df.level<status['profile'])==df.mark.astype(bool)).all()
 data=pd.concat([pd.read_csv(root/f'signals_{name}.csv')for name in names],ignore_index=True)
 t=df.merge(data,on=['id','split','domain','area'],validate='1:1')
 assert len(t)==len(data)==len(df) and (t.truth_count==t.tp+t.fn).all()
 assert ((t.area==0)|(t.area==65536)).eq(~t.alert|(t.area==65536)).all()
 assert not ((t.area==65536)&(t.level>=0)).any()
 return t
def quality(t,m):
 # Any nonempty mask counts as a raw alarm. Uniform predictions keep their original review status.
 q=summarize(t,m)
 q['uniform_one']=int((t.area==65536).sum())
 q['uniform_zero']=int((t.area==0).sum())
 q['manual_only']=int(((t.level>=0)&(~m)).sum())
 q['marked_empty']=int(((t.level>=0)&(~m)&t.bad).sum())
 q['marked_correct']=int(((t.level>=0)&(~m)&t.hit).sum())
 q['empty_pixels']=int(t.loc[t.bad,'fp'].sum())
 q['empty_pixels_auto']=int(t.loc[t.bad&~m,'fp'].sum())
 q['empty_auto']=int((t.bad&(t.area<65536)).sum())
 q['empty_auto_left']=int((t.bad&(t.area<65536)&~m).sum())
 q['auto_hits']=int((t.hit&(t.area<65536)).sum())
 q['auto_hits_left']=int((t.hit&(t.area<65536)&~m).sum())
 q['parents']=int(t.parent.nunique())
 return q
def trial(t):
 # All levels were fixed before inspecting the review labels.
 result=[];summaries=[]
 for minimum in (1,2,3,4):
  gate=t.level>=minimum
  npos=int((gate&t.alert&(t.truth_count>0)).sum())
  valid=(npos==0 and not (gate&t.domain.eq('road')).any() and not (gate&~t.alert).any())
  for name,u in t.groupby('split',sort=False):
   res=quality(u,gate.loc[u.index]);result.append(dict(minimum=minimum,split=name,accepted=bool(valid),**res))
  for name,parts in [('held',held),('held_forest',['unseen','medium_test']),('prior',['eval','road_eval'])]:
   s=t[t.split.isin(parts)]
   if s.empty:continue
   z=quality(s,gate.loc[s.index]);result.append(dict(minimum=minimum,split=name,accepted=bool(valid),**z))
   if name=='held':summaries.append(dict(minimum=minimum,accepted=bool(valid),false=z['false'],left=z['false_left'],nonempty_moved=z['moved_nonempty'],missed=z['moved_hits'],pixels=z['lost_tp']))
 return pd.DataFrame(result),summaries
def amass(regular,new):
 df=full(regular,known);u=full(new,held)
 assert set(u.split)==set(held)and len(u)==1191 and len(df)==1744
 allrows=pd.concat([df,u],ignore_index=True)
 assert allrows.id.is_unique
 return allrows
def accept(catalog_name,blind_name,prefix):
 t=amass(catalog_name,blind_name)
 proof=read(root/'freeze.json')
 assert all(sha(root/f)==pin for f,pin in proof.items())
 v,summ=trial(t)
 assert len(summ)==4
 win=next(k for k in summ if k['accepted'])
 v.to_csv(prefix+'_options.csv',index=False)
 level=win['minimum']
 print('GATE',summ)
 print('minimum',level)
 print(v[(v.minimum==level)&v.split.isin(held+['held','held_forest','prior'])][['split','n','empty','false','false_left','moved_nonempty','hit','lost_tp','moved_badpixels','uniform_one']].to_string(index=False))
 ci={}
 for parts,label in [(['unseen'],'unseen'),(held,'held'),(['medium_test','unseen'],'held_forest'),(['eval','road_eval'],'prior')]:
  z=t[t.split.isin(parts)].copy()
  ci[label]=intervals(z,z.level>=level,n=5000)
  print(label,'paired_drop',ci[label]['paired_drop'],'n clusters with hit',ci[label]['groups_with_hit'])
 out=dict(frozen=sha(root/'freeze.json'),reference=sha(root/(catalog_name+'.csv')),blind=sha(root/(blind_name+'.csv')),threshold=level,pass_all=summ,all_pass=win,cis=ci)
 with open(prefix+'_locked.json','x') as fd:json.dump(out,fd,indent=1)
if __name__=='__main__':
 if sys.argv[1]=='prior':
  t=full(sys.argv[2],known);df,_=trial(t)
  print(df[(df.split=='prior')][['minimum','accepted','n','false','false_left','moved_hits','moved_nonempty','marked_correct','manual_only','uniform_one']].to_string(index=False))
 else:accept(*sys.argv[1:])
