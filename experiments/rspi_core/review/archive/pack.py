from support import *
from pathlib import Path as P
import os,sys,json,resource,time
root=P(__file__).resolve().parent;arr=root/'array'
torch.set_num_threads(1)
def pack(part):
 x=np.load(arr/f'{part}_rgb.npy',mmap_mode='r',allow_pickle=False)
 p=np.lib.format.open_memmap(arr/f'{part}_desc.npy',mode='w+',dtype=np.float32,shape=(len(x),19,64,64))
 if part in ('dev','add','eval'):
  y=np.load(arr/f'{part}_truth.npy',mmap_mode='r',allow_pickle=False)
  t=np.lib.format.open_memmap(arr/f'{part}_frac.npy',mode='w+',dtype=np.float32,shape=(len(x),1,64,64))
  for i in range(0,len(y),12):
   sl=slice(i,i+12);v=target(torch.tensor(y[sl])).numpy()
   assert (v.sum(axis=(1,2,3))*16==y[sl].sum(axis=(1,2))).all()
   t[sl]=v
  t.flush();del t,y
 for i in range(0,len(x),8):
  if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>1300*(1<<20):raise RuntimeError('host limit')
  sl=slice(i,i+8)
  d=describe(torch.tensor(x[sl])).numpy()
  assert d.shape==p[sl].shape and np.isfinite(d).all()
  p[sl]=d
 p.flush()
 print(part,len(x),int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1<<20)),flush=True)
if __name__=='__main__':
 for part in sys.argv[1:]or['dev','add','eval','medium_dev']:pack(part)
