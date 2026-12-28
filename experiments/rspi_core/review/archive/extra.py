"""Process strictly disjoint input frames, without opening any new target images."""
from catalog import *
import cv2,zipfile,re,sys
cv2.setNumThreads(1)
raw=D/'confirmation/raw'
bundles={'road':(raw/'road/LEVIR-MCI-dataset.zip','8f7d52298fa3ca32aec983e84addef80f61ad7d981c0ff97a92c5880c4b83e9d','LEVIR-MCI-dataset/images'),
 'medium':(raw/'forest/Forest-Change-dataset.zip','424931a075f00f8cf21d4d2f622df688de559494844df4876b59bde13d3d855d','Forest-Change-dataset/images')}
def checkzip(kind):
 f,pin,pref=bundles[kind]
 with f.open('rb')as fd:assert hashlib.file_digest(fd,'sha256').hexdigest()==pin
 return f,pref
def extra_old():
 out={}
 for split,job,batch in [('dev','mixedlocal',next((D/'panels').glob('5da662*')).name),('eval','nextagent','10d8b7ef4c4fa363')]:
  entries=frame(split);pair=mcp(batch)
  keys=read(D/f'protocol/{job}.answers.json',read(D/f'protocol/{job}.job.json')['evidence_key'])
  for i,key in keys.items():
   if key['domain']!='road':continue
   e=entries[i];l=fetch(pair,i)['live'];m=l['deliveries'][0]
   assert m['tool']=='rs_mci_detect_roads'
   mask=m['artifacts']['mask_label'];x,y=[e['inputs'][z] for z in ('before','after')]
   out[i]=dict(split='road_'+split,parent=split+'_'+key['parent'],domain=key['domain'],a=x,b=y,sha_a=e['pins'][x],sha_b=e['pins'][y],ref=mask,sha_ref=l['artifacts'][mask],target=key['target'],sha_target=key['target_sha256'])
 assert len(out)==217
 save(out,'road_old.json')
def prep(kind,prior):
 f,pref=checkzip(kind)
 p=root/'tiles';p.mkdir(exist_ok=True)
 order=lambda name:hh(f'extra-alert-20261226/{kind}/{name}'.encode())
 with zipfile.ZipFile(f)as z:
  for split,goal,n in ([('train','medium_dev',64),('val','medium_test',31)] if kind=='medium'else[('val','road_extra',400),('test','road_test',600)]):
   names=[P(q).name for q in z.namelist()if re.fullmatch(pref+'/'+split+'/A/'+split+r'_\d+\.png',q)]
   assert len(names)==len(set(names)) and len(names)>=n,(kind,split,len(names))
   if kind=='road':
    permitted=set((P(os.environ['SRC'])/f'Multi_change/data/LEVIR_MCI/{split}.txt').read_text().splitlines())
    known={e['parent'][5:] for e in read('road_old.json').values()if e['split']=='road_eval'}
    assert len(known)==192
    names=list((set(names)&permitted)-known)
   assert len(names)>=n
   ls=sorted(names,key=order)[:n];out={};dropped=[]
   for name in ls:
    j=name[-10:-4];k=goal+'_'+j
    source=lambda role:pref+f'/{split}/{role}/'+name
    label=source('label');assert 0<z.getinfo(label).file_size<3000000
    row=dict(split=goal,parent=k,domain='road'if kind=='road'else'forest480',label_source=label)
    digests={};bad=None;images={}
    for role in ('a','b'):
     loc=source(role.upper());assert 0<z.getinfo(loc).file_size<3000000
     with Image.open(io.BytesIO(z.read(loc)))as im:
      assert im.mode in ('RGB','RGBA')and im.format in ('PNG','JPEG')
      t=np.asarray(im.convert('RGB'))
     if kind=='medium':
      assert t.shape==(480,480,3);t=cv2.resize(t,(256,256),interpolation=cv2.INTER_LINEAR)
     assert t.shape==(256,256,3)
     h=fp(t)
     if h in prior or h in digests:bad=prior.get(h,digests.get(h))
     digests[h]=[goal,k,role];images[role]=t
    if bad is not None:dropped.append([name,bad]);continue
    prior.update(digests)
    for role,t in images.items():
     path=p/f'{k}_{role}.png';assert not path.is_symlink()
     Image.fromarray(t).save(path,compress_level=1)
     assert np.array_equal(t,np.asarray(Image.open(path)))
     row[role]=str(path);row['sha_'+role]=sha(path)
    out[k]=row
   print(goal,'of',n,'kept',len(out),'dropped',len(dropped),flush=True)
   save(out,goal+'.json');save(dropped,goal+'_dropped.json')
 save(prior,kind+'_keys.json')
def with_truth(batch):
 data=read(root/(batch+'.json'))
 if batch in ('road_old',):
  for i,row in data.items():yield i,arr(row['target'],row['sha_target'],'L')
  return
 kind='medium' if batch.startswith('medium')else'road'
 if batch.endswith('_test'):
  lock=read(root/('freeze_'+kind+'.json'))
  assert batch+'.json' in lock
  for f,pin in lock.items():assert sha(root/f)==pin
 f,_=checkzip(kind)
 with zipfile.ZipFile(f)as z:
  for k,e in data.items():
   with Image.open(io.BytesIO(z.read(e['label_source'])))as im:t=np.array(im)
   if kind=='medium':
    assert t.shape==(480,480)
    y=cv2.resize(np.uint8(t!=0),(256,256),interpolation=cv2.INTER_LINEAR)
   else:
    if t.ndim==3:t=t[:,:,0]
    assert t.shape==(256,256) and np.isin(t,[0,128,255]).all()
    y=np.uint8(t==128)
   assert y.shape==(256,256)
   yield k,y
if __name__=='__main__':
 for string in (root/'extra.pins').read_text().splitlines():
  pin,x=string.split();assert sha(root/x)==pin
 extra_old()
 prior=read('prior_keys.json')
 for k in ['medium','road']:prep(k,prior)
