"""Official MCI road detector, original tie order. Only caches its pre-argmax margins; never modifies old artifacts."""
import os,sys,json,time,hashlib,resource,numpy as np
from pathlib import Path as P
from PIL import Image
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
root=P(__file__).resolve().parent;src=P(os.environ['SRC']);d=P(os.environ['D'])
sys.path[:0]=[str(src),str(d/'memory_control')]
import mac_pressure as mp
def h(p):
 with P(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check():
 m=mp.memory();foot=mp.usage()['footprint_mib']
 if m['pressure']!=1 or m['swap_mib']>start['swap_mib']+450 or foot>3850:raise RuntimeError(f"safety stop {m} {foot}")
 return {**m,'foot':foot,'maxrss':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1048576,1)}
def verify(z,e):
 assert z.dtype==np.float32 and z.shape==(256,256) and np.isfinite(z).all()
 if 'ref' in e:
  assert h(e['ref'])==e['sha_ref']
  with Image.open(e['ref'])as im:assert np.array_equal(np.asarray(im),z>0),i
def run(batch,limit):
 global i
 t=time.monotonic();data=json.loads((root/(batch+'.json')).read_text());p=root/'margins';p.mkdir(exist_ok=True)
 print('initial',batch,len(data),mp.total_mib(),start,check())
 assert h(src/'mcp_services/mci_road/backend.py')=='dd7d1b33887b7cce986464a00dbf7574831f2dca4df41ba44e2e838970944ea5'
 from mcp_services.mci_road.backend import RoadDetector,road_mask_from_logits
 wt=P(os.environ['MAC'])/'RS-Weight/mci/MCI_model.pth';check()
 pin=h(wt);assert pin=='34c6926342c40fdd6d50b43d50257cb46cb6b61763448de9ee551828a64b3eb9'
 model=RoadDetector(wt,'cpu');print('loaded',pin,check(),time.monotonic()-t)
 hist=root/('infer_'+batch+'.jsonl')
 cache={r['id']:r for r in map(json.loads,hist.read_text().splitlines())}if hist.exists()else{}
 done=skips=0
 for i,e in data.items():
  if limit and done>=limit:break
  status=check()
  for k in ('a','b'):assert h(e[k])==e['sha_'+k]
  target=p/(i+'.npy')
  if i in cache and target.exists() and h(target)==cache[i]['sha'] and cache[i]['pins']==[e['sha_a'],e['sha_b']]:
   verify(np.load(target,allow_pickle=False),e);skips+=1;continue
  start_time=time.perf_counter_ns()
  v=model.predict_logits(P(e['a']),P(e['b']))
  m=road_mask_from_logits(v)
  ms=(time.perf_counter_ns()-start_time)/1e6
  a=v.detach().cpu().numpy()[0];z=a[1]-np.maximum(a[0],a[2])
  # In a class 1/2 tie the original argmax selects class 1. Record the smallest positive float for a tie.
  z[(z==0)&(m==1)]=np.nextafter(np.float32(0),np.float32(1))
  assert np.array_equal(m,z>0);verify(z,e)
  tmp=p/(i+'.part.npy');np.save(tmp,z,allow_pickle=False);tmp.replace(target)
  stats=check()
  with hist.open('a')as fd:fd.write(json.dumps(dict(id=i,split=e['split'],ms=ms,sha=h(target),pins=[e['sha_a'],e['sha_b']],**stats))+'\n')
  done+=1
  if done%40==0 or done<=2:print('n',done,'skip',skips,'elapsed',round(time.monotonic()-t,2),'ms',round(ms,2),stats)
 print('done',batch,done,skips,round(time.monotonic()-t,2),check())
if __name__=='__main__':
 with mp.one_batch():
  start=mp.memory()
  run(sys.argv[1],int(sys.argv[2])if len(sys.argv)>2 else 0)
