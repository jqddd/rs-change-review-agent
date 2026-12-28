"""Offline parity check. Reads original responses only after checking the request digest."""
import collections,contextlib,hashlib,json,os,tempfile
from pathlib import Path
from PIL import Image
from agent_framework.adaptive import run_adaptive
from agent_framework.scene_intent import resolve_scene_intent

cc=Path(os.environ['CC'])
batch = json.loads((cc/'deepseek/dsfresh.json').read_bytes())['batch']
if len(batch)!=16 or any(ch not in '0123456789abcdef' for ch in batch): raise ValueError('Invalid reference batch')
logs=cc/'panels'/batch/'live'
v=Path(os.environ['VFY'])
read=lambda p:json.loads(p.read_bytes())
sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
tools={k:v for k,v in read(cc/'discovery/tools.json').items() if k not in read(cc/'discovery/audit.json')['blocked']}
assert len(tools)==40
entries=read(cc/'protocol/dsfresh.entries.json')
counts=collections.Counter(); guard=collections.Counter()
canonical=lambda x:json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':'))
class Model:
 def __init__(self,p):
    self.records=read(p/'planner.json')
    self.proof=read(p/'prompt-evidence.json')
 def chat(self,messages):
    s,m=messages
    assert s['role']=='system' and m['role']=='user'
    q=json.loads(m['content']);r=self.records.pop(0);e=self.proof.pop(0)
    assert sha(s['content'])==e['effective']
    assert canonical(q)==canonical(r['data'])
    assert sha(canonical([s['content'],q]))==e['bill']['expected']
    assert sha(r['raw'])==e['response']
    counts[e['type']]+=1
    return r['raw']
class VerifiedCalls:
 def __init__(self,p,temp):
    self.run_dir=temp
    self.log=read(p/'invocations.json')
    self.tools=tools
 def invoke(self,tool,args):
    saved=self.log.pop(0)
    assert saved['tool']==tool and saved['ok']
    expected=saved['arguments'].copy()
    assert args.keys()==expected.keys()
    for k,a in args.items():
        if k!='output_dir':assert a==expected[k],(tool,k)
    if tool=='rs_select_change_tools':
        # The old selector did not include rgb_pair_size. Derive it independently from both source files.
        with Image.open(args['image_before']) as before,Image.open(args['image_after']) as after:
            assert before.size==after.size and before.mode==after.mode=='RGB'
            saved['result']['diagnostics']['rgb_pair_size']=list(before.size)
    return saved

with tempfile.TemporaryDirectory(dir=v) as tmp:
 for i,(k,entry) in enumerate(entries.items()):
    p=logs/k;ref=read(p/'adaptive_result.json')
    bridge=VerifiedCalls(p,Path(tmp)); model=Model(p)
    trace=run_adaptive(bridge,model,entry['question'],**entry['inputs'],confirm_alignment=True,guided=True)
    for item in ('status','reason','intent','decisions','calls','deliveries','prechecks'):
        assert trace.get(item)==ref.get(item),(k,item,trace['status'],trace['reason'],str(trace.get(item))[:80])
    assert not bridge.log and not model.proof and not model.records
    assert trace['guidance']['goal']=='product_guide'
    counts[trace['guidance']['selection']]+=1;counts[trace['status']]+=1
    result=resolve_scene_intent(entry['question'],proposed_task_id=trace['intent']['task'])
    guard[result.status]+=1
    if i%200==0:print(i+1,dict(counts),flush=True)
assert counts==dict(contract=966,history=100,prior_prompt=100,standard=866,completed=827,needs_review=139),counts
print('full replay OK',dict(counts),'separate host input check',dict(guard))
