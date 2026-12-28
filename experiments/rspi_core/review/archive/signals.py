"""Work only with exact verified raw outputs. Labels are consumed by the scoring harness, never the features."""
from catalog import *
from extra import with_truth
import sys,cv2
cv2.setNumThreads(1)
def indexbatch(batch):
 return read(root/(batch+'.json'))
def cache(batch):
 j=root/('infer_'+batch+'.jsonl');return {e['id']:e for e in map(json.loads,j.read_text().splitlines())}
def margin(k,e,log):
 p=root/'margins'/(k+'.npy')
 assert log[k]['pins']==[e['sha_a'],e['sha_b']] and sha(p)==log[k]['sha'],k
 z=np.load(p,allow_pickle=False);assert z.dtype==np.float32 and z.shape==(256,256)and np.isfinite(z).all()
 if 'ref'in e:assert np.array_equal(z>0,arr(e['ref'],e['sha_ref'],'L'))
 return z
def metric(k,e,z,y):
 m=np.uint8(z>0);gt=y.sum().item();tp=(m&y).sum().item();n=m.sum().item()
 return dict(id=k,split=e['split'],domain=e['domain'],parent=e['parent'],area=n,tp=tp,fp=n-tp,fn=gt-tp,truth_count=gt,alert=n>0,hit=tp>0,bad=(gt==0 and n>0))
def micro(z):
 m=np.uint8(z>0);n=int(m.sum())
 c,ll,s,_=cv2.connectedComponentsWithStats(m,connectivity=8)
 blob=s[1:,4];lam=blob.max() if blob.size else 0
 dd={'peak':z.max(),'log_area':np.log1p(n),'islands':c-1,'largest':lam,'brightness':z.mean(),'dispersion':z.std(),'q975':np.percentile(z,97.5)}
 for i in [4,16,64,256]:
  dd[f'top{i}']=np.partition(z.ravel(),-i)[-i:].mean()
 for i in [1,2,3,4,5,6]:
  dd[f'mass{i}']=(z>=i).sum()
 dd['volume']=np.maximum(z,0.).sum()
 dd['energy']=np.square(np.maximum(z,0.)).sum()
 dd['avgp']=z[m>0].mean() if n else z.max()
 for i in [3,7,15,31]:dd[f'core{i}']=cv2.blur(z,(i,i)).max()
 return dd
def data(batch,part=None,labels=True,allow_partial=False):
 rows=[];data=indexbatch(batch);log=cache(batch)
 actual={k:e for k,e in data.items()if not part or part==e['split']}
 if allow_partial:actual={k:e for k,e in actual.items()if k in log}
 if labels and batch in ('old','add','unseen'):truths=((k,groundtruth(e))for k,e in actual.items())
 elif labels:truths=with_truth(batch)
 else:truths=((k,None)for k in actual)
 for k,y in truths:
  if k not in actual:continue
  e=actual[k];z=margin(k,e,log)
  r=metric(k,e,z,y) if labels else {'id':k,'split':e['split'],'parent':e['parent']}
  rows.append(dict(**r,**micro(z)))
 assert len(rows)==len(actual)
 return pd.DataFrame(rows)
def basis(df,rank='peak'):
 h=df[df.alert]
 n=h[h.truth_count>0];p=h[h.tp>0];b=h[h.bad];v=[]
 for k in [rank,'area','largest','top16','core7','volume','energy','mass2']:
  cuts=(p[k].min(),n[k].min())
  v.append((k,*[float(z) for z in cuts],(b[k]<cuts[0]).sum(),(b[k]<cuts[1]).sum(),n[n[k]<cuts[0]].shape[0]))
 return pd.DataFrame(v,columns=['var','min_hit','min_pos','avoided_hit','avoided_pos','lost_pos'])
if __name__=='__main__':
 for v in sys.argv[1:]:
  nm,*part=v.split('/')
  q=data(nm,part[0]if part else None)
  t=root/('signals_'+(part[0]if part else nm)+'.csv');q.to_csv(t,index=False)
  print(v,len(q),q.bad.sum(),q.hit.sum(),q.alert.sum())
  print(basis(q).round(3).to_string(index=False))
