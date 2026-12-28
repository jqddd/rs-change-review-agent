"""Replay exact stored pre-argmax margins with the actual CPU service code; none of the labels are opened."""
import os,sys,time,csv,json,numpy as np,hashlib,resource
from PIL import Image
from pathlib import Path as P
root=P(__file__).resolve().parent;repo=P(os.environ['WNET'])
sys.path[:0]=[str(repo),os.environ['D']+'/memory_control']
import torch,mac_pressure as mp
from mcp_services.cross_scene.alert_rules import grade as grade_signal,advice
from agent_framework.alert_profile import MINIMUM
from agent_framework.alert_evidence import public_alert_fields,FOREST_SHA256,ROAD_SHA256,VERSION
torch.set_num_threads(4)
def h(p):
 with P(p).open('rb')as s:return hashlib.file_digest(s,'sha256').hexdigest()
def load(p):return json.loads(P(p).read_bytes())
def run(batches,save):
 rows=[];anchor=mp.usage()['footprint_mib']
 for batch in batches:
  if batch in ['unseen','medium_test','road_test']:
   ruleset=root/('freeze_road.json'if batch=='road_test'else'freeze.json')
   keys=load(ruleset)
   assert keys[os.path.relpath(repo/'mcp_services/cross_scene/alert_rules.py',root)]==h(repo/'mcp_services/cross_scene/alert_rules.py')
  src=load(root/f'{batch}.json');log={v['id']:v for v in map(json.loads,(root/f'infer_{batch}.jsonl').read_text().splitlines())}
  assert set(src)==set(log)
  for k,e in src.items():
   if mp.usage()['footprint_mib']>950:raise RuntimeError('limit')
   road=e['domain']=='road'
   if road:task,model,tool,digest='road_change','T02','rs_mci_detect_roads',ROAD_SHA256
   else:task,model,tool,digest='forest_change','T05','rs_forestchat_detect_forest_changes',FOREST_SHA256
   path=root/'margins'/(k+'.npy');assert log[k]['sha']==h(path)and log[k]['pins']==[e['sha_a'],e['sha_b']]
   for j in ['a','b']:assert h(e[j])==e['sha_'+j]
   z=np.load(path,allow_pickle=False);pixels=int((z>0).sum());assert np.isfinite(z).all()
   logits=torch.from_numpy(np.stack([z*0,z,z*0]if road else[z*0,z]).reshape(1,-1,256,256))
   # Capture the RGB data from the already decoded frames exactly as in the service.
   with Image.open(e['a'])as aa,Image.open(e['b'])as bb:
    aa.load();bb.load()
    start=time.perf_counter_ns();cpu=time.process_time_ns()
    frames=None if road else[np.asarray(aa),np.asarray(bb)]
    level=grade_signal(task,logits,frames) if 0<pixels<65536 else -1
    flag=advice(level,MINIMUM)
    cpu=(time.process_time_ns()-cpu)/1e6;wall=(time.perf_counter_ns()-start)/1e6
   diag={'total_pixels':65536,'changed_pixels':pixels};proj={'device':'cpu','task':task,'weight_sha256':digest}
   if flag:diag.update(alert_policy=VERSION,alert_evidence=flag)
   fields=public_alert_fields(dict(priority='balanced',task_id=model,operation='detect',requirement='standard',delivery_count=1,status='delivered'),{'tool':tool},dict(tool=tool,ok=True,result=dict(diagnostics=diag,provenance=proj)))
   assert (fields.get('suppress_auto_alert')is True)==(flag=='weak')
   row=dict(id=k,split=e['split'],batch=batch,domain=e['domain'],area=pixels,minimum=MINIMUM,level=level,band=flag or 'original',hold=int(flag=='weak'),mark=int(flag=='uncertain'),action=fields.get('alert_action','original'),base_ms=log[k]['ms'],extra_ms=wall,cpu_ms=cpu)
   rows.append(row)
   if len(rows)%200==0:print('processed',len(rows),mp.usage(),flush=True)
 with (root/(save+'.csv')).open('w')as fd:
  w=csv.DictWriter(fd,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 sidecar=dict(profile=MINIMUM,version=VERSION,foreground=anchor,end=mp.usage(),peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,policy=h(repo/'mcp_services/cross_scene/alert_rules.py'),output_sha=h(root/(save+'.csv')),batches=batches)
 (root/(save+'.json')).write_text(json.dumps(sidecar,indent=1))
 for b in sorted(set(q['split']for q in rows)):
  t=[r for r in rows if r['split']==b]
  print(b,len(t),'weak',sum(r['hold']for r in t),'marked',sum(r['mark']for r in t),'ms',np.quantile([r['extra_ms']for r in t],[.5,.95,1]).round(3))
if __name__=='__main__':run(sys.argv[2:],sys.argv[1])
