"""Audit the real MCP deliveries before joining any expected tasks or status labels."""
import sys,json,hashlib,collections,re
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from phrases_catalog import D,check,verify,doc,digest,EXAMPLES,BLOCKS,ARM
sys.path.insert(0,str(D))
from report import confirm,csvout
from monitor_publish import save_publication
from setup_tools import save

def receipts(batch,job):
    lock=verify()
    check(job in lock['jobs'] and re.fullmatch('[0-9a-f]{16}',batch),'job missing')
    spec=lock['jobs'][job]
    arm,block=spec['arm'],spec['block']
    base=D/'runs'/batch
    tx=doc(base/'transport.json')
    meta=doc(base/'run.json')
    check(tx['release']==digest(D/'release/workbench.json') and tx['server']=='rs_cross_scene_workbench','wrong MCP source')
    check(meta['panel_hash']==digest(EXAMPLES/'sealed.json') and meta['catalog']=='missions','wrong data source')
    check(tx['mode']==arm==meta['mode']=='rules' and tx['group']==block and tx['job']==job and tx['custom'],'unexpected job')
    check(tx['study']==digest(HERE/'lock.json') and tx['batch']==meta['batch']==batch and 'analyze_request' in tx['tools'],'incorrect registration')
    prompts=doc(HERE/(block+'.json'))
    keys=[v['key']for v in prompts]
    check(len(keys)==len(set(keys))==24 and keys==[v['key']for v in tx['receipts']],'wrong order')
    catalog=doc(EXAMPLES/'requests.json')
    runs={}
    for spec,query in zip(tx['receipts'],prompts,strict=True):
        k=spec['key']
        request=dict(catalog[k],question=query['question'])
        result,stages=confirm(spec,base,request,meta,False)
        check(not result['geometry_verified'] and result['planner']=='diagnostic_rules','unexpected source')
        check(spec['checksum']==digest(base/k/'result.json'),'changed execution')
        calls=doc(base/k/'planner.json')
        check(calls and calls[0]['mode']=='rules' and all(a['mode'] in ('rules','visual') for a in calls),'unknown decision maker')
        check(not any('alignment' in c['tool'] or 'registration' in c['tool']for c in stages),'unexpected registration')
        runs[k]=result,stages
    return runs,block,arm
def score(batch,job):
    runs,block,arm=receipts(batch,job)
    reference=doc(EXAMPLES/'answers.json')
    rows=[]
    for i,(k,(r,stages)) in enumerate(runs.items(),1):
        ans=reference[k]
        task=ans['task'];intent=r.get('intent') or {};status=r['status']
        valid_task=intent.get('task','unknown')==task
        exact=valid_task and all(intent.get(f)==ans[f] for f in ('operation','requirement'))
        delivered=r['verified_deliveries']
        tools=[d['tool']for d in delivered]
        strong=exact and len(tools)==(2 if ans['operation']=='chain' else 1) and status in ('completed','needs_review')
        detector=sum(v['tool']!='rs_select_change_tools'for v in r['calls'])
        stop=status in ans['accepted'] and status in ('needs_input','unsupported') and not tools
        rows.append(dict(order=i,key=k,block=block,arm=arm,group=ans['group'],target=task,question=r['question'],
                actual=intent.get('task','unknown'),match=valid_task,exact=exact,delivered=strong,automatic=strong and status=='completed',
                pending=strong and status=='needs_review',state=status,expected=status in ans['accepted'],safe_stop=stop,
                detector_calls=detector,outputs=len(tools),tools=' | '.join(tools),stop_reason=r['reason'],
                calls=len(stages),verified_files=len(r['artifacts']),receipt=digest(D/'runs'/batch/k/'result.json')))
    prime=[r for r in rows if r['group']=='primary'];guard=[r for r in rows if r['group']=='guard']
    check({p['target'] for p in prime}==set(f'T{i:02d}' for i in range(1,19)) and len(guard)==6,'incomplete coverage')
    def tot(code):return sum(int(r[code]) for r in prime)
    summary=dict(job=job,main=len(prime),**{s:tot(s)for s in ('match','exact','delivered','automatic','pending')},
          correct_t13=sum(r['target']=='T13' and r['match'] and r['safe_stop'] for r in prime),
          guard=len(guard),expected_stop=sum(r['expected']for r in guard),
          safe_stop=sum(r['safe_stop']for r in guard),guard_called=sum(r['detector_calls']>0 for r in guard),
          guard_delivered=sum(r['outputs']>0 for r in guard),calls=sum(r['calls']for r in rows),
          verified_files=sum(r['verified_files']for r in rows),m3=0)
    return rows,summary,ARM[arm],BLOCKS[block]
def publish(batch,job):
    rows,stat,who,which=score(batch,job)
    folder=D/'runs'/batch/'report';folder.mkdir(exist_ok=True)
    csvout(folder/'summary.csv',[stat]);csvout(folder/'selection.csv',rows)
    save(folder/'evidence.json',dict(study=digest(HERE/'lock.json'),transport=digest(folder.parent/'transport.json'),batch=batch,summary=stat))
    save(folder/'audit.json',dict(rows=rows,order=[r['key'] for r in rows]))
    title='遥感监测 18 类 · '+who+' · '+which
    msg=f"本轮主任务识别 {stat['match']}/18，按目标交付 {stat['delivered']}/18，自动完成 {stat['automatic']}/18。"
    points=[f"主请求中 {stat['pending']} 项已交付并要求人工复核。T13 的本机不支持单独报告，未当成交付。",f"6 条反例中 {stat['safe_stop']} 条无产物且按预期合理停止，{stat['guard_called']} 条进入检测，{stat['guard_delivered']} 条给出产物。"]
    methods=[f"通过原工作台的 analyze_request 逐项执行。核对 {stat['calls']} 次工具调用和 {stat['verified_files']} 份文件，未调用配准模块。"]
    limits=["只核对任务识别、推理和交付。输入复用已登记样例，不能按新的独立测试影像计数。","同一调度使用事先编写的问法，未测自然用户分布。"]
    body='\n\n'.join(['# '+title,msg,*points,*methods,*limits,'工作台批次 '+batch])+'\n'
    save_publication(folder,batch,msg,points,methods,limits,['summary.csv','selection.csv','evidence.json','audit.json'],body,'24 条执行记录均与原项目输入和产物摘要一致。',title)
    print(msg)
if __name__=='__main__':publish(*sys.argv[1:])
