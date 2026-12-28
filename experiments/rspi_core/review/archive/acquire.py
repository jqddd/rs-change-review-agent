"""Retrieve fixed-revision, public JL1 training samples. Local relative names from a verified manifest only."""
import re,sys,hashlib,json,subprocess,concurrent.futures as cf,time,random,os
from pathlib import Path
p=Path(__file__).resolve().parent;src=p/'train.idx.json'
h=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert h(src)=='3a3319d57d6ff56ba2d1c38df0b229c82b3f1fabf9d48158965f771b3332e82f'
data=json.loads(src.read_bytes())
items={e['path']:e for e in data if e['type']=='file'}
assert len(items)==732 and all(re.fullmatch(r'images/train/(?:A|B|label)/train_[0-9]{6}\.png',f) for f in items)
assert {int(z.split('_')[-1][:-4]) for z in items}==set(range(1,245))
indices=sorted(range(1,245),key=lambda i:hashlib.sha256(f'forest-alert-checkpoints-20261226/{i}'.encode()).hexdigest())
assert len(indices)==244
url='https://huggingface.co/datasets/JimmyBrocko/JL1-CD-Trees/resolve/60a648583f839778ad32a51df232eb62c5b218ef/'
def pull(k):
 r=items[k]
 out=p/'public'/k
 assert not out.is_symlink() and out.resolve().is_relative_to(p)
 out.parent.mkdir(exist_ok=True,parents=True)
 def valid(f):return f.is_file() and f.stat().st_size==r['size'] and h(f)==r['lfs']['oid']
 if valid(out):return 'skip'
 tmp=out.with_suffix('.download');assert not tmp.is_symlink()
 for j in range(3):
  res=subprocess.run(['/usr/bin/curl','-q','--proto','=https','--proto-redir','=https','--silent','--show-error','-L','--fail','--connect-timeout','15','--max-time','52','--max-filesize',str(r['size']+2048),'-o',str(tmp),url+k],capture_output=True)
  if res.returncode==0 and valid(tmp):
   tmp.replace(out);return 'ok'
  if res.returncode==22 and b'429' in res.stderr:time.sleep(65)
  else:time.sleep((j+1)*1.5)
 print('pending',k,res.returncode,res.stderr.decode('utf8','replace')[:100],flush=True);return 'retry'
if __name__=='__main__':
 from collections import Counter
 purpose=sys.argv[1] if len(sys.argv)>1 else 'all'
 set1=indices[:100];set2=indices[100:]
 todo=[f'images/train/{w}/train_{i:06d}.png' for i in (indices if purpose=='all' else (set1 if purpose=='aux'else set2)) for w in ('A','B','label')]
 counts=Counter();t=time.time()
 with cf.ThreadPoolExecutor(max_workers=3)as pool:
  for i,r in enumerate(pool.map(pull,todo),1):
   counts[r]+=1
   if i%20==0: print(i,len(todo),dict(counts),round(time.time()-t,2),flush=True)
 print('total',dict(counts),flush=True)
 if counts['retry']:sys.exit(2)
