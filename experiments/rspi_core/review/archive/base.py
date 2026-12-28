from pathlib import Path as P
from collections import Counter
import numpy as np, pandas as pd
import csv,io,os,hashlib,json,time
from PIL import Image
D,A,root,R,S=[P(os.environ[k])for k in ('D','A','FF','R','S')]
K=R/'tool-combination-20261224'
FC='rs_forestchat_detect_forest_changes';AU='rs_bifa_sysu_detect_changes'
planpin='7057c29327971468869873a305c798e58db6c64a4e87032a7051cb6d7af6736e'
hh=lambda b:hashlib.sha256(b).hexdigest()
sha=lambda f:hh(P(f).read_bytes())
assert sha(P(os.environ.get('REVIEW_PROTOCOL', root/'PLAN.md')))==planpin
def read(f,h=None):
 b=P(f).read_bytes()
 if h:assert hh(b)==h,f
 return json.loads(b)
def arr(f,h,mode):
 b=P(f).read_bytes();assert hh(b)==h,f
 with Image.open(io.BytesIO(b))as im:
  assert im.mode==mode and im.size==(256,256),(im.size,im.mode)
  x=np.array(im)
  if mode=='L':assert x.max()<=1
  return x
def save(data,f):
 (root/f).write_text(json.dumps(data,ensure_ascii=False,indent=1,default=lambda x:x.item())+'\n')
def mcp(batch):
 folder=D/'panels'/batch
 ret=read(folder/'transport.json')['receipt']
 r=read(folder/'closed.json',ret['sha256'])['receipts']
 return folder,r
def fetch(pair,k):
 b,rx=pair
 v=read(b/'records'/(k+'.json'),rx[k]);assert v['id']==k
 return v
def oldorder():
 p=D/'supplement/ranks.csv'
 assert sha(p)==read(D/'supplement/ranking.json')['rank']
 return pd.read_csv(p)
def original(split):
 k='mixed' if split=='dev' else 'fresh'
 return pd.read_csv(A/k/'counts.csv',dtype={'parent':str})
def frame(split):
 job='mixedlocal' if split=='dev'else 'nextagent'
 pn=D/f'protocol/{job}.job.json'
 pin=read(pn)
 return read(D/f'protocol/{job}.entries.json',pin['entries'])
def report(x):
 return float(2*x.tp/(2*x.tp+x.fp+x.fn))
