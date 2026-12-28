from base import *
from collections import defaultdict
from acquire import items,indices
def catalog(which):
 out={}
 assert sha(root/'features.csv')=='9726f6945e27bfec0a1e3bc0a2d34868a766150f54f42f5ce9640229ed0eec4e'
 ft=pd.read_csv(root/'features.csv')
 for split,job,batch in [('dev','mixedlocal',next((D/'panels').glob('5da662*')).name),('eval','nextagent','10d8b7ef4c4fa363')]:
  entries=frame(split);pair=mcp(batch)
  keys=read(D/f'protocol/{job}.answers.json',read(D/f'protocol/{job}.job.json')['evidence_key'])
  for row in ft[ft.split==split].itertuples():
   i=row.id;key=keys[i];e=entries[i];l=fetch(pair,i)['live'];mask=l['deliveries'][0]['artifacts']['mask_label']
   assert row.mask_sha==l['artifacts'][mask]
   x,y=[e['inputs'][z] for z in ('before','after')]
   out[i]=dict(split=split,parent=split+'_'+key['parent'],domain=key['domain'],a=x,b=y,sha_a=e['pins'][x],sha_b=e['pins'][y],ref=mask,sha_ref=row.mask_sha,area=row.s_npix,target=key['target'],sha_target=key['target_sha256'])
 assert len(out)==686
 save(out,'old.json')
def fp(x):
 # D4 invariant key via binary equality of every pixel; source supplied 256x256 only.
 assert x.shape==(256,256,3) and x.dtype==np.uint8
 return min(hh(np.ascontiguousarray(np.rot90(a,k)).data) for a in [x,x[:,::-1]] for k in range(4))
def crosscheck():
 seen={}
 for split in ['dev','eval']:
  entries=frame(split)
  for i,e in entries.items():
   for z in ['before','after']:
    f=e['inputs'][z]; b=P(f).read_bytes();assert hh(b)==e['pins'][f]
    with Image.open(io.BytesIO(b)) as im:
     if im.size!=(256,256):continue
     k=fp(np.asarray(im.convert('RGB')))
    if k in seen:print('previously shared orientations',i,z)
    seen[k]=[split,i,z]
 print('256x256 original frame count',len(seen),flush=True)
 save(seen,'prior_keys.json')
def windows(array):
 assert array.shape[:2]==(512,512)
 return [array[256*r:256*r+256,256*c:256*c+256].copy()for r in range(2)for c in range(2)]
def triplet(i):
 paths=[f'images/train/{role}/train_{i:06d}.png'for role in ['A','B','label']]
 for s in paths:
  p=root/'public'/s;assert p.is_file()and p.stat().st_size==items[s]['size']and sha(p)==items[s]['lfs']['oid'],s
 return [str(root/'public'/s) for s in paths]
def new_set(part):
 assert part in ('add','unseen')
 for line in (root/'new.pins').read_text().splitlines():
  pin,f=line.split();assert sha(root/f)==pin
 if part=='unseen':prior=read(root/'add_keys.json')
 else:prior=read(root/'prior_keys.json')
 out={};dropped=[];p=root/'tiles';p.mkdir(exist_ok=True)
 for i in (indices[:100] if part=='add' else indices[100:]):
  a,b,label=triplet(i);data={}
  for role,f in [('a',a),('b',b)]:
   with Image.open(f)as im:
    assert im.mode in ('RGB','RGBA')and im.size==(512,512) and im.format in ('PNG','TIFF') and im.n_frames==1
    if im.format=='TIFF':assert tuple(im.tag_v2.get(258,()))==(8,8,8)
    data[role]=windows(np.asarray(im.convert('RGB')))
  keys={};why=None
  for role,ls in data.items():
   for j,tile in enumerate(ls):
    k=fp(tile)
    if k in prior or k in keys:why=['duplicate RGB frame under D4',prior.get(k,keys.get(k))]
    keys[k]=[part,i,j,role]
  if why:
   dropped.append([i,why]);continue
  prior.update(keys)
  for j in range(4):
   ix=f'j{i:03d}_{j}';row=dict(split=part,parent=f'train_{i:06d}',domain='forest',tile=j,label_source=label,sha_label=items[f'images/train/label/train_{i:06d}.png']['lfs']['oid'])
   for role,ls in data.items():
    path=p/f'{ix}_{role}.png';assert not path.is_symlink()
    Image.fromarray(ls[j]).save(path,compress_level=2)
    assert np.array_equal(np.asarray(Image.open(path)),ls[j])
    row[role]=str(path);row['sha_'+role]=sha(path)
   out[ix]=row
 print(part,len(out),'dropped',dropped,flush=True)
 save(prior,part+'_keys.json');save(out,part+'.json');save(dropped,part+'_dropped.json')
def groundtruth(e):
 if e['split'] in ('dev','eval'):return arr(e['target'],e['sha_target'],'L')
 if e['split']=='unseen':
  lock=read(root/'freeze.json');assert lock['unseen.json']==sha(root/'unseen.json')
  for rel,pin in lock.items():assert sha(root/rel)==pin
 src=P(e['label_source'])
 assert sha(src)==e['sha_label']
 with Image.open(src)as im:
  t=np.asarray(im)
 if t.ndim==3:t=t[:,:,:3].max(axis=-1)
 assert np.isin(t,[0,1,255]).all()and t.shape==(512,512)
 return windows(np.uint8(t!=0))[e['tile']]
if __name__=='__main__':
 import sys
 for what in sys.argv[1:]:
  if what=='old':catalog(what);crosscheck()
  else:new_set(what)
