"""Bind a dedicated public comparison tool into this workbench only."""
import sys,json,hashlib,os,copy
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
S=BASE/'source'
W=BASE/'workbench'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,d):
 t=p.with_suffix('.tmp')
 t.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
 if p.is_file() and 'pairs' in [i.name for i in HERE.iterdir()] and p.name=='study.json' and sha(t)!=sha(p):
  raise ValueError('New config cannot be mixed into completed cases')
 t.replace(p)
os.umask(0o077)
m=json.loads((W/'agent/mcp.json').read_text())
d=json.loads((W/'deployment.json').read_text())
entry=S/'mcp_services/scene_c/study_detector.py'
weight=BASE.parents[1]/'Change-Agent-Mac/algorithms/snunet/checkpoints/snunet_levir_c16.pth'
assert sha(weight)=='314d74b0b16261e6d0917b995673de660c7b13e02e475aeec019dca9e98ef671'
services={}
for alias in ['tinycd','snunet']:
 x=copy.deepcopy(d['services']['tinycd'])
 x['args']=['-I','-B','-X','utf8','-X','study_detector='+alias,str(entry)]
 x['entry_sha256']=sha(entry)
 x['cwd']=str(entry.parent)
 x['env'].update(RS_NUM_THREADS='3')
 if alias=='snunet':
  x['env']['RS_WEIGHT_PATH']=str(weight)
  x['tools']=['rs_snunet_c16_detect_buildings']
 services[alias]=x
cfg={'output':str(HERE),'web':{'path':str(W/'web.json'),'sha256':sha(W/'web.json')},
 'archives':{'val':{'path':str(BASE.parent/'review-gain-20261222/data/levir_val.zip'),'count':64,
                     'sha256':'0739bb257b0237631e58d196da6530bc82ff2eb5acb8056cd8444d2f94d058c7'},
             'test':{'path':str(BASE.parent/'m3-mac-test-20261221/downloads/levir_test.zip'),'count':128,
                     'sha256':'0bdf73ebd220f392fd58dea8b6cb0e369a8d8d2f59c29827d2349178e3131287'}},
 'snunet':{'path':str(weight),'sha256':sha(weight)},'detectors':services}
p=HERE/'study.json'
dump(p,cfg)
server=copy.deepcopy(m['mcpServers']['scene_c'])
server['args']=['-B','-m','mcp_services.scene_c.study','--config',str(p),'--sha256',sha(p)]
server['timeout']=600
m['mcpServers']['scene_c_study']=server
batch=copy.deepcopy(server)
batch['args'][2]='mcp_services.scene_c.shared'
batch['timeout']=1800
m['mcpServers']['scene_c_batch']=batch
dump(W/'agent/mcp.json',m)
print('Linked:',list(m['mcpServers']),sha(p))
