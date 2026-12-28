"""Frozen official detector. Only caches its pre-argmax margins; never modifies old artifacts."""
import os,sys,json,time,hashlib,resource,numpy as np
from pathlib import Path as P
from PIL import Image
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
root=P(__file__).resolve().parent;src=P(os.environ['SRC']);d=P(os.environ['D'])
sys.path[:0]=[str(src),str(d/'memory_control')]
import mac_pressure as mp
def h(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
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
 assert h(src/'algorithms/forest_change/inference.py')=='ff02c652dbc4ae987efbdff4bc67262584096bc4e0124b01c513d2b7592c135c'
 from algorithms.forest_change.inference import ForestChangeDetector,binary_mask_from_logits
 wt=P(os.environ['MAC'])/'RS-Weight/forest_change/Forest-Change_model.pth';check()
 model=ForestChangeDetector(wt,'cpu');print('loaded',model.weight_sha256,check(),time.monotonic()-t)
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
  m=binary_mask_from_logits(v)
  ms=(time.perf_counter_ns()-start_time)/1e6
  a=v.detach().cpu().numpy()[0];z=a[1]-a[0]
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
