"""Cached images and truth for development only. Keep held-out labels out of these files."""
from catalog import *
import sys
def prep(groups,which):
 files={};f=root/'array';f.mkdir(exist_ok=True)
 for idpart in groups:files.update(read(idpart+'.json'))
 for part in which:
  data={k:v for k,v in files.items()if v['split']==part};n=len(data)
  assert n>0
  xx=np.lib.format.open_memmap(f/(part+'_rgb.npy'),mode='w+',dtype=np.uint8,shape=(n,2,256,256,3))
  info={};ts=[]
  if part in ['dev','add','eval']:
   yy=np.lib.format.open_memmap(f/(part+'_truth.npy'),mode='w+',dtype=np.uint8,shape=(n,256,256))
  for index,(k,v) in enumerate(data.items()):
   for j,t in enumerate(['a','b']):xx[index,j]=arr(v[t],v['sha_'+t],'RGB')
   info[k]=dict(index=index,domain=v['domain'],parent=v['parent'])
   if part in ['dev','add','eval']:
    yy[index]=groundtruth(v);ts.append(int(yy[index].sum()))
    if 'ref'in v:assert np.array_equal(np.unique(yy[index]),np.unique(groundtruth(v)))
  xx.flush();del xx
  if ts:
   yy.flush();del yy
   z=np.asarray(ts);print(part,len(z),'positive',int((z>0).sum()),np.percentile(z[z>0],[0,5,50,95,100]),'total',sum(ts),flush=True)
  else:print(part,'input only',n,flush=True)
  save(info,f/(part+'.json'))
if __name__=='__main__':
 if len(sys.argv)==1:prep(['old','medium_dev','add'],['dev','add','eval','medium_dev'])
 else:prep(sys.argv[1:],sys.argv[1:])
