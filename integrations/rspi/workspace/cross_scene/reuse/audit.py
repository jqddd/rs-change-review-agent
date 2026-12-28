"""Rebuild the order, first-use decisions and masks after closing the local workbench session."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
use_imports()
from register import message
from monitor_audit import (np,approved_weights,checkfile,validate,detector,STAGES,SELECT,verify_mask,
    permitted,steps,SPECIAL,OUTPUTS,live,csvout)
from monitor_publish import save_publication
from collections import Counter
def route(row):
    i=row.get('intent') or {}
    tool,outputs=live({'live':row})
    fields=(i.get('task'),i.get('operation'),i.get('requirement'),i.get('priority','balanced'))
    return fields,tool,outputs.get('mask_label')
def checked_run(batch,job):
    spec,_=checked(job,batch,filehash(REG))
    cfg,cat=order(job)
    root=RUN/batch
    tx=read(root/'transport.json')
    log=E/(batch+'.jsonl')
    events=[json.loads(l)for l in log.read_bytes().splitlines()]
    need(events[0]['start']==job and events[-1]['exit']==0 and not any(e.get('stop')for e in events),'incomplete process')
    need(tx['batch']==batch and tx['job']==job and tx['release']==filehash(REG) and tx['server']=='rs_cross_scene_reuse'
          and tx['tool']=='run_reuse_panel' and tx['entry']=='rs-reuse','wrong endpoint')
    rec=tx['receipt']
    need(rec['batch']==batch and rec['job']==job and rec['count']==len(cat) and rec['registered']==filehash(REG),'wrong receipt')
    doc=read(ensure(root/'closed.json',rec['sha256']))
    need(doc['batch']==batch and doc['job']==job and doc['seal']==filehash(REG) and doc['mode']=='offline-first-answer','wrong series')
    need(doc['order']==cfg['order'] and set(doc['receipts'])==set(cat),'wrong input order')
    first=read(ensure(R/(job+'.first.json'),spec['first']))
    his=read(ensure(D/'confirmation/history.json',cfg['history']))['f1']
    src=D/'panels'/spec['original_batch']
    parent=read(ensure(src/'closed.json',spec['original_closed']))
    need(parent['name']==spec['source'] and parent['billing']['api']==spec['original_calls'],'unexpected reference')
    actual=read(ensure(src/'live.json',parent['live_sha256']))
    need(actual['order']==cfg['order'],'reference order differed')
    refs=approved_weights()
    seen=set();cases=[];status=Counter();cost=Counter()
    for idx,k in enumerate(doc['order'],1):
        entry=cat[k];validate(entry)
        row=read(ensure(root/'decisions'/(k+'.json'),doc['receipts'][k]))
        base=read(ensure(src/'decisions'/(k+'.json'),actual['receipts'][k]))
        prior=read(ensure(src/'records'/(k+'.json'),parent['receipts'][k]))
        need(prior['id']==k and prior['live']==base,'different original decision or ID')
        folder=root/'live'/k
        for path,h in row['files'].items():checkfile(folder/path,h,folder)
        for path,h in row['artifacts'].items():checkfile(path,h,folder)
        trace=read(folder/'adaptive_result.json')
        need(trace['question']==entry['question'] and row['status']==trace['status'] and row['intent']==trace.get('intent')
             and row['deliveries']==trace['deliveries'] and row['calls']==trace['stages'],'wrong trace')
        m=message(entry);sig=key(m);ref=first[sig]
        logs=read(folder/'planner.json')
        memo=logs[0]
        method='repeat' if sig in seen else 'first'
        need(memo['method']==method and memo['message']==sig and memo['data']==json.loads(m[1]['content']),'input drift')
        need(memo['reply']==ref['reply'] and digest(memo['reply'])==memo['response']==ref['response'],'intent drift')
        if method=='first':
            old=read(ensure(src/'live'/k/'planner.json',base['files']['planner.json']))[0]
            need(old['mode']=='deepseek'and old['raw']==ref['reply'] and old['data']==memo['data'] and ref['position']==idx,'not first response')
        seen.add(sig)
        for slot in logs[1:]:
            val=slot['data'];tools=set(val['candidates'])
            proposed=json.loads(slot['reply'])['tool']
            allow=(tools==set(his)and val['task']=='T03'and val['priority']=='balanced'and val['requirement']=='standard'and not val['previous_failed'])
            need(slot['method']==('history'if allow else 'defer') and proposed==(max(his,key=his.get)if allow else ''),'unexpected secondary choice')
            need(not any(t.get('reference')for t in val['candidates'].values()) and '/Users/' not in json.dumps(val) and k not in json.dumps(val),'unexpected metadata')
        cost.update(l['method']for l in logs)
        inv=read(folder/'invocations.json')
        need([c['tool']for c in inv]==[c['tool']for c in row['calls']],'call sequence')
        for call in inv:
            tool=call['tool']
            need('alignment' not in tool and 'registration' not in tool,'unexpected spatial registration')
            if tool==SELECT and call['ok']:
                z=call['result']['diagnostics'];args=call['arguments']
                need(not z['alignment_check_performed'] and not z['geometry_verified'] and not args['dataset_id'] and args['task_id']==row['intent']['task'],'unexpected selector')
                need(not any(t.get('evaluations')or t.get('reference_evidence')for t in z['candidates']),'unexpected external evidence')
                for file in z['input_evidence']:need(entry['pins'].get(file['path'])==file['sha256'],'input changed')
        if row['deliveries']:
            dd=row['deliveries'][0];name=dd['tool'];intent=row['intent']
            need(len(row['deliveries'])==1 and name in row['precheck'][0]and permitted(intent,steps(intent)[0],name),'ineligible model')
            call=next(a for a in inv if a['tool']==name and a['ok'])
            files=detector(folder,entry,call,dd['artifacts'],refs)
            need(SPECIAL.get(name,OUTPUTS.get(intent['task'],{'mask_label'}))<=set(files),'missing artifact')
        a,t,p=route(row);b,u,q=route(base)
        both=bool(p and q)
        if q:checkfile(q,base['artifacts'][q],src/'live'/k)
        eq=bool(both and np.array_equal(verify_mask(p),verify_mask(q)))
        rec=dict(index=idx,id=k,method=method,prompt=sig,first_position=ref['position'],source=spec['source'],
             secondary=','.join(l['method']for l in logs[1:]),task=a[0],operation=a[1],requirement=a[2],priority=a[3],
             state=row['status'],reason=row['reason'],tool=t or '',prior_tool=u or '',prior_state=base['status'],
             exact_goal=a[:3]==b[:3],same_priority=a[3]==b[3],same_candidates=row['precheck']==base['precheck'],
             same_tool=t==u,same_state=row['status']==base['status'],same_reason=row['reason']==base['reason'],
             has_output=bool(row['deliveries']),has_mask=bool(p),prior_mask=bool(q),comparable=both,identical=eq,
             calls=len(inv),detector_calls=sum(c['tool'] not in STAGES for c in inv),files=len(row['artifacts']),receipt=doc['receipts'][k])
        status[row['status']]+=1;cases.append(rec)
        if idx%200==0:print('checked',idx,flush=True)
    need(doc['actions']==dict(cost) and set(first)==seen and doc['states']==dict(status),'tally mismatch')
    need(cost['first']==len(first) and cost['repeat']+cost['first']==len(cases),'incomplete cache')
    # No task labels are joined until all current and reference receipts pass.
    gold=read(ensure(D/'protocol'/(spec['source']+'.answers.json'),cfg['evidence_key']))
    for r in cases:
        goal=r['task']==gold[r['id']]['task'] and r['operation']=='detect'and r['requirement']=='standard'
        r['correct_delivery']=goal and r['has_output']
        r['automatic']=r['correct_delivery'] and r['state']=='completed'
    stats={k:sum(r[k]for r in cases)for k in ('exact_goal','same_priority','same_candidates','same_tool','same_state','same_reason',
               'has_output','has_mask','prior_mask','comparable','identical','calls','detector_calls','files','correct_delivery','automatic')}
    stats.update(job=job,batch=batch,n=len(cases),first=cost['first'],repeat=cost['repeat'],history=cost['history'],defer=cost['defer'],
        observed_original_calls=spec['original_calls'],added_api=0,m3=0,source=spec['original_batch'],
        peak_group_mib=events[-1]['peak_group_mib'],resource_log=filehash(log),registration=filehash(REG),receipt=tx['receipt']['sha256'])
    return cases,stats
def publish(batch,job):
    cases,s=checked_run(batch,job)
    base=RUN/batch/'report'
    base.mkdir(exist_ok=True)
    csvout(base/'summary.csv',[s]);csvout(base/'selection.csv',cases)
    write(base/'evidence.json',s)
    title='任务复用 · '+('五类新图' if job=='reuse-fresh'else '九类混排')
    msg=f"本地重跑 {s['n']} 条，按目标交付 {s['correct_delivery']} 条，其中自动完成 {s['automatic']} 条。首次答复 {s['first']} 条，后续复用 {s['repeat']} 条。"
    points=[f"原调度发出 {s['observed_original_calls']} 次规划请求。{s['history']} 次二次选择采用历史分数，{s['defer']} 次无法按该规则决定。",
       f"目标与原调度一致 {s['exact_goal']} 次，最终工具相同 {s['same_tool']} 次，状态相同 {s['same_state']} 次。双方都有二值图的 {s['comparable']} 条中，逐像素相同 {s['identical']} 条。"]
    methods=[f"本机 RSPi 使用已核验的首次回复和项目原有的精确复用，重新执行 {s['calls']} 次工具调用，核验 {s['files']} 份产物，未用 M3。"]
    limits=['所有首答均来自先前实测，新增付费请求为零。未测线上延迟或实际费用节省。','问法重复来自批量测试设计。不同表达需分别规划。可比图只限双方均有二值输出的输入。']
    body='\n\n'.join(['# '+title,msg,*points,*methods,*limits,'工作台批次 '+batch])+'\n'
    save_publication(base,batch,msg,points,methods,limits,['summary.csv','selection.csv','evidence.json'],body,'首次答复与此前记录一致，工具及掩膜按原始输出核验。',title)
    print(msg)
if __name__=='__main__':publish(*sys.argv[1:])
