"""Replay frozen decisions and original tool outputs. Only the new review is live."""
import sys
from pathlib import Path
from copy import deepcopy
from uuid import uuid4

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agent_framework.uniform_review import run_reviewed, COMPARE, PEERS
from scripts.run_paired18 import (ROOT, OUT, RUNS, CAT, REPORT, SERVICES, MCPBridge, read, save,
                                  bound, sha, stamp, signature, LIMIT)


class SavedChat:
    def __init__(self,folder,audit):
        self.folder,self.audit,self.index=folder,audit,0

    def chat(self,messages):
        path=self.folder/f'chat-{self.index}.json'
        assert sha(path)==self.audit[f'{self.folder.parent.name}/agent/chat-{self.index}']
        row=read(path)
        assert stamp(messages)==row['request']
        self.index+=1
        return row['answer']


class ReplayPrefix(MCPBridge):
    def invoke(self,name,args):
        idx=len(self.invocations)
        if idx>=len(self.prefix):
            if name not in {COMPARE,*PEERS.get(self.task,())}:
                raise AssertionError('Unexpected new call')
            return super().invoke(name,args)
        key=self.prefix[idx]
        path=OUT/'observations'/key/'invocations.json'
        assert key==signature(name,args) and sha(path)==self.audit[key]
        item,=read(path)
        assert key==signature(item['tool'],item['arguments'])
        for f in item.get('verified_artifacts',[]):
            assert sha(f['path'])==f['sha256']
        self.invocations.append(item)
        return item


def main():
    plan=read(REPORT/'cases.json')
    catalog=read(CAT)
    audit=read(REPORT/'audit.json')['records']
    spec=read(REPORT/'verified-protocol.json')
    assert spec['cases']==sha(REPORT/'cases.json') and spec['catalog']==stamp(catalog)
    assert all(sha(ROOT/p)==digest for p,digest in spec['source'].items())
    dest=ROOT/'outputs/uniform-review'/uuid4().hex[:10]
    print(dest,flush=True)
    rows={}
    for key,j in plan['jobs'].items():
        prior=RUNS/key/'agent'
        assert sha(prior/'trace.json')==audit[key+'/agent']
        old=read(prior/'trace.json')
        chat=SavedChat(prior,audit)
        bridge=ReplayPrefix(SERVICES,dest/key)
        bridge.prefix=old['observations']
        bridge.audit=audit
        bridge.task=old['intent'].get('task')
        bridge.tools=deepcopy(catalog['tools'])
        trace=run_reviewed(bridge,chat,j['question'],max_calls=LIMIT,**bound(j['args']))
        assert chat.index==len(old['llm_s'])
        assert trace['stages'][:old['calls']]==old['stages']
        for field in ('intent','decisions','deliveries','status','reason'):
            assert trace[field]==old[field]
        assert trace['calls']==len(bridge.invocations)<=LIMIT
        row=dict(status=trace['status'],reason=trace['reason'],extra_calls=trace['calls']-old['calls'],
                 record=str(bridge.run_dir.relative_to(ROOT)),review=trace.get('review'))
        if row['review']:
            print(key,row['review'],flush=True)
        else:
            assert not row['extra_calls']
        rows[key]=row
        save(dest/'checks.json',rows)
    assert len(rows)==45
    assert {k for k,r in rows.items() if r['review']}=={'T01a','T01b','T03a'}
    assert all(r['extra_calls']==2 and r['review']['state'] in ('uniform_agreement','disagreement')
               for r in rows.values() if r['review'])
    print('Verified',len(rows),'live calls',sum(r['extra_calls'] for r in rows.values()))


if __name__=='__main__':
    main()
