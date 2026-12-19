"""Run live adaptive decisions vs two frozen policies on shared MCP observations."""
import argparse
import json
import re
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Lock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.paired18_cases import ROOT, OUT, REPORT, MODEL, LIMIT, save, read, build
from scripts.compare_task18_policies import intent, route
from agent_framework.adaptive import (run_adaptive, SELECT, POINT, AUTO, INIT, UPDATE,
                                     Stop, sha, verify, shortlist)
from agent_framework.mcp_bridge import MCPBridge, load_services

CAT = OUT/'live/catalog.json'
SERVICES = load_services(ROOT/'configs/agent/services.json')
ARMS = ('fixed','rule','agent','given_fixed','given_rule')
LOCKS = {}
GPU = Lock()
NATIVE = Lock()
PROFILE = 'rs_analyze_image_pair'
RUNS = OUT/'verified-runs'


def stamp(x):
    return sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def bound(args):
    return {k:str((ROOT/v).resolve()) if isinstance(v,str) else v for k,v in args.items()}


def signature(name,args):
    return stamp([name,{k:v for k,v in args.items() if k!='output_dir'}])


class Shared:
    """Deduplicate identical tool arguments within this frozen corpus, never model decisions."""
    def __init__(self,folder,tools,offline=False):
        self.tools=tools
        self.run_dir=folder
        folder.mkdir(parents=True,exist_ok=True)
        self.calls=[]
        self.offline=offline

    def invoke(self,name,args):
        key=signature(name,args)
        folder=OUT/'observations'/key
        path=folder/'invocations.json'
        server=self.tools[name]['server']
        with LOCKS.setdefault(key,Lock()):
            if not path.exists():
                if self.offline:
                    raise AssertionError('Missing observation in offline replay: '+key)
                gate=Lock() if server in ('domain_review','sar_change','sar_flood','burn_change',
                        'dynamicworld_transition','sccd_monitor','cold_monitor','hyperspectral_cva','m3c2') else (
                        NATIVE if server=='irg_mcs' else GPU)
                with gate:
                    bridge=MCPBridge(SERVICES,folder)
                    bridge.tools=self.tools
                    result=bridge.invoke(name,dict(args,output_dir=str(folder/'artifacts')))
                    print('MCP',name,result['ok'],round(result['elapsed_seconds'],2),flush=True)
            row,=read(path)
            assert signature(row['tool'],row['arguments'])==key
            for a in row.get('verified_artifacts',[]):
                assert Path(a['path']).resolve().is_relative_to(folder.resolve()) and sha(a['path'])==a['sha256']
            self.calls.append(key)
            return row


class Recorded:
    def __init__(self,folder,client):
        self.folder=folder
        self.client=client
        self.history=[]

    def chat(self,messages):
        # The live planner uses the question and field names, then curated tool metadata.
        data=json.dumps(messages,ensure_ascii=False)
        if re.search(r'[A-Za-z]:[\\\\/]|data:image|file://',data):
            raise ValueError('Unexpected path or image payload')
        path=self.folder/f'chat-{len(self.history)}.json'
        if not path.exists():
            if self.client is None:
                key=self.folder.parent.name
                prior=read(OUT/'runs'/key/'agent'/path.name)
                assert prior['request']==stamp(messages)
                save(path,prior)
            else:
                t=time.monotonic()
                answer=self.client.chat(messages)
                save(path,dict(request=stamp(messages),answer=answer,seconds=time.monotonic()-t))
        item=read(path)
        assert item['request']==stamp(messages)
        self.history.append(item)
        return item['answer']


def baseline(bridge,t,q,x,conditional):
    """Original decision functions, with the same safety/verification checks as the Agent."""
    info={}
    for field in ('before','after'):
        if field in x:
            with open(x[field],'rb') as f:
                info['image_'+field]=list(struct.unpack('>II',f.read(24)[16:24]))
    if 'manifest' in x:
        obj=read(Path(x['manifest']))
        # A historical time series also has identity and series_path. Only the
        # online monitor consumes its first manifest as an initialization.
        info['analysis_manifest']=True
        if t=='T07' and 'identity' in obj and 'series_path' in obj:
            info['initialization_manifest']=True
        info['point']=obj.get('point')
    if 'update' in x:
        info['update_manifest']=True
    picks=route(t,q,info,conditional)
    result=dict(intent=dict(task=t),chosen=picks,deliveries=[],status='needs_input',reason='no_route')
    if not picks:
        return result
    state=None
    try:
        for tool in picks:
            op={POINT:'point',AUTO:'automatic',INIT:'initialize',UPDATE:'update'}.get(tool,'detect')
            plan=dict(task=t,operation=op,requirement='standard')
            if tool==UPDATE:
                if not state:
                    raise Stop('needs_input','missing_state')
                args=dict(analysis_manifest=x['update'],state_path=state)
            elif 'manifest' in x:
                args=dict(analysis_manifest=x['manifest'])
            else:
                args=dict(image_before=x['before'],image_after=x['after'])
            rec=bridge.invoke(SELECT,dict(task_id=t,operation=op,dataset_id='',
                            available_tools=sorted(bridge.tools),**args))
            if not rec['ok']:
                raise Stop('failed','precheck_failed')
            selection=rec['result']['diagnostics']
            options=shortlist(plan,op,selection,bridge.tools,x.get('confirm_alignment',False))
            if tool not in options:
                raise Stop('needs_input','no_eligible_tool')
            evidence={e['path']:e['sha256'] for e in selection['input_evidence']}
            assert all(evidence.get(p)==sha(p) for p in args.values() if p!=state)
            call=bridge.invoke(tool,args)
            if not call['ok']:
                raise Stop('failed','detector_failed')
            files=verify(call,plan,tool,state)
            state=files.get('monitor_state')
            result['deliveries'].append(dict(tool=tool,artifacts=files))
            d=call['result']['diagnostics']
            if d.get('total_pixels') and d.get('changed_pixels') in (0,d['total_pixels']):
                raise Stop('needs_review','uniform_prediction')
        result.update(status='completed',reason='required_artifacts_verified')
    except Stop as exc:
        result.update(status=exc.status,reason=str(exc))
    return result


def main():
    parser=argparse.ArgumentParser()
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--live',action='store_true')
    modes.add_argument('--replay',action='store_true',help='Use the original run after correcting the input adapter')
    parser.add_argument('--discover',action='store_true')
    args=parser.parse_args()
    if args.discover:
        if (REPORT/'verified-protocol.json').exists() or args.replay:
            raise ValueError('Use a fresh directory for a new run')
        MCPBridge(SERVICES,CAT.parent).discover()
    catalog=read(CAT)
    assert not catalog['discovery_errors']
    cases=read(REPORT/'cases.json')
    assert cases==build()
    sources=['scripts/paired18_cases.py','scripts/run_paired18.py','scripts/compare_task18_policies.py',
             'agent_framework/adaptive.py','agent_framework/tool_selection.py','configs/agent/services.json']
    protocol=dict(source={s:sha(ROOT/s) for s in sources},catalog=stamp(catalog),
                  cases=sha(REPORT/'cases.json'),arms=list(ARMS),model=MODEL,limit=LIMIT)
    path=REPORT/'verified-protocol.json'
    if args.replay:
        original=read(REPORT/'original-protocol.json')
        assert original==dict(protocol,source={**protocol['source'],
            'scripts/run_paired18.py':original['source']['scripts/run_paired18.py']})
    if path.exists():
        assert read(path)==protocol
    else:
        save(path,protocol)
    client=None
    if args.live:
        from agent_framework.credentials import get_deepseek_key
        from agent_framework.lagent_agent import DeepSeekChat
        client=DeepSeekChat(get_deepseek_key(),model=MODEL,network_retries=1)

    def one(key):
        j=cases['jobs'][key]
        q,x=j['question'],bound(j['args'])
        for arm in ARMS:
            if arm=='agent' and not (args.live or args.replay):
                continue
            folder=RUNS/key/arm
            if (folder/'trace.json').exists():
                continue
            bridge=Shared(folder,catalog['tools'],args.replay)
            llm=Recorded(folder,client)
            if arm=='agent':
                trace=run_adaptive(bridge,llm,q,**x,max_calls=LIMIT)
            else:
                t=j['task'] if arm.startswith('given_') else intent(q)
                trace=baseline(bridge,t,q,x,arm.endswith('rule'))
            assert len(bridge.calls)<=LIMIT
            trace.update(case=key,arm=arm,protocol=stamp(protocol),observations=bridge.calls,
                         llm_s=[h['seconds'] for h in llm.history])
            if args.replay:
                previous=read(OUT/'runs'/key/arm/'trace.json')
                assert previous['protocol']==stamp(original)
                if arm=='agent' or not key.startswith('T16'):
                    assert previous==dict(trace,protocol=stamp(original))
            save(folder/'trace.json',trace)
            print(key,arm,trace['status'],trace['reason'],flush=True)
    order=sorted(cases['jobs'], key=lambda k:k[:3] not in ('T13','T01','T07','T05'))
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(one,k) for k in order]
        for f in futures:
            f.result()
    assert cases==build()


if __name__=='__main__':
    main()
