"""Read signed-by-digest local records. Never invokes a model or a network endpoint."""
from pathlib import Path
import json,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from verify import verify,doc,digest,check,confirm,D,EXAMPLES,BLOCKS,score,csvout,save
from agent_framework.vision_scene import TASKS
from report import KIND,STATE
E=HERE/'evidence'
OLD='d784d93990decd0c'
OLD_HASH='f2b28e90edcf952d1818b5494b56ec8ea879da5da608cc7a9088f67953f854a9'
ROOT=D.parent/'workbench'/'project'
def published(batch):
    f=D/'runs'/batch/'report'
    rec=doc(f/'published.json')
    pub=doc(f/'publication.json')
    path=Path(rec['report'])
    man=doc(path.parent/'manifest.json')
    check(path.resolve()==ROOT/man['report']['path'] and man['status']=='done' and rec['task']==path.parent.name,'wrong publication')
    check(digest(path)==rec['reportHash'] and rec['batch']==pub['batch']==batch,'changed report')
    check(set(Path(k).name for k in rec['files'])==set(pub['artifacts'])==set(pub['digests']),'missing file')
    for name in rec['files']:
        p=Path(name)
        check(p.resolve().is_relative_to(path.parent) and digest(f/p.name)==pub['digests'][p.name]==digest(p),'changed exhibit')
    return rec
def technical():
    folder=D/'runs'/OLD
    rec=published(OLD)
    meta=doc(folder/'run.json')
    tr=doc(folder/'transport.json')
    check(meta['panel_hash']==digest(EXAMPLES/'sealed.json') and meta['catalog']=='missions','different sample bank')
    check(tr['mode']==meta['mode']=='rules' and not tr['custom'] and tr['release']==OLD_HASH,'different historical run')
    for mod in ('pipeline','router'):
        check(meta[mod]==digest(D.parent/'source/mcp_services/cross_scene'/(mod+'.py')),'different code')
    base=doc(EXAMPLES/'requests.json')
    ans=doc(EXAMPLES/'answers.json')
    res={}
    for z in tr['receipts']:
        k=z['key']
        if ans[k]['group'] not in ('primary','guard'):continue
        check(k not in res,'duplicate key')
        r,_=confirm(z,folder,base[k],meta,False)
        i=r.get('intent') or {}
        a=ans[k]
        known=i.get('task','unknown')==a['task']
        exact=known and all(i.get(w)==a[w] for w in ('operation','requirement'))
        good=exact and len(r['verified_deliveries'])==(2 if a['operation']=='chain' else 1) and r['status'] in ('completed','needs_review')
        res[k]=dict(target=a['task'],group=a['group'],question=r['question'],match=known,exact=exact,delivered=good,
            automatic=good and r['status']=='completed',state=r['status'],source=a['source'],kind=a['kind'],result_sha256=z['checksum'])
    check(len(res)==24 and sum(r['group']=='primary'for r in res.values())==18,'incomplete tasks')
    return res
def collect(job):
    receipt=doc(E/('receipt-'+job+'.json'))
    state=doc(E/('web-'+job+'-session.json'))
    batch=receipt['batch']
    reg=published(batch)
    check(reg==doc(E/(job+'.json')) and reg['mode']=='rspi-rs-phrasing' and reg['study']==digest(HERE/'lock.json'),'unregistered job')
    check(receipt['command']=='rs-phrasing' and receipt['mode']==job and receipt['method']=='RSPi WebSocket','wrong origin')
    check(receipt['project']==state['project'] and receipt['session']==state['session'],'session changed')
    check(receipt['task']==reg['task'] and receipt['report']==reg['report'],'wrong task')
    types=[i['type'] for i in receipt['frames']]
    check('rspi-report' in types and 'rs-phrasing-outcome' in types and types.index('rspi-report')<types.index('rs-phrasing-outcome'),'no report event')
    path=E/(batch+'.jsonl')
    controls=[json.loads(l) for l in path.read_bytes().splitlines()]
    check(controls[0]['start']==job and controls[-1]['exit']==0 and not any(r.get('stop')for r in controls),'aborted')
    rows,stats,_,description=score(batch,job)
    f=D/'runs'/batch/'report'
    check(doc(f/'audit.json')['rows']==rows and doc(f/'evidence.json')['summary']==stats,'published results differ')
    return rows,dict(**stats,description=description,batch=batch,task=reg['task'],session=state['session'],
                     project=state['project'],peak_group_mib=controls[-1]['peak_group_mib'],pressure_events=controls[-1]['pressure_events'],
                     transport=digest(f.parent/'transport.json'),memory_log=digest(path),ws=digest(E/('receipt-'+job+'.json')),report=reg['reportHash'])
def outcome(x):
    if x['automatic']:return '完成'
    if x['delivered']:return '待复核'
    if not x['match']:return '未识别' if x.get('actual','unknown')=='unknown' else '错分到 '+x['actual']
    if not x['exact']:return '目标或操作不符'
    return STATE.get(x['state'],x['state'])
def main():
    jobs=verify()['jobs']
    old=technical()
    if '--prior' in sys.argv:
        print('original', {f:sum(z[f] for z in old.values() if z['group']=='primary') for f in ('match','exact','delivered','automatic')})
        return
    here=HERE/'results'
    here.mkdir(exist_ok=True)
    allrows=[];runs=[]
    for job in jobs:
        rows,meta=collect(job)
        check(set(old)=={x['key'] for x in rows},'different catalogue')
        allrows.extend(rows);runs.append(meta)
    check(len({x['question']for x in allrows})==len(allrows)==72,'repeated request')
    for k in ('task','batch','session'):check(len(set(r[k] for r in runs))==3,'reused '+k)
    check(len(set(r['project'] for r in runs))==1,'different project')
    main=[r for r in allrows if r['group']=='primary']
    guards=[r for r in allrows if r['group']=='guard']
    check(len(main)==54 and len(guards)==18,'incomplete')
    grouped=[]
    for k,v in sorted(old.items(),key=lambda p:p[1]['target']):
        if v['group']!='primary':continue
        t=v['target']
        cur={r['block']:r for r in main if r['key']==k}
        check(len(cur)==3 and set(cur)==set(BLOCKS),'mismatched keys')
        grouped.append(dict(key=k,task=t,name=TASKS[t],kind=KIND[v['kind']],source=v['source'],original=outcome(v),
             **{b:outcome(cur[b]) for b in BLOCKS},**{key:sum(r[key] for r in cur.values())for key in ('match','exact','delivered','automatic','pending')}))
    totals={k:sum(r[k] for r in runs) for k in ('main','match','exact','delivered','automatic','pending','correct_t13','guard','expected_stop','safe_stop','guard_called','guard_delivered','calls','verified_files','m3')}
    for k in ('match','exact','delivered','automatic','pending'):
        check(totals[k]==sum(r[k] for r in main),'totals mismatch')
        totals['all_three_'+k]=sum(r[k]==3 for r in grouped)
    totals['failed_controls']=sum(r['state']=='failed' for r in guards)
    totals['wrong_delivery']=sum(r['outputs']>0 and not r['delivered'] for r in main)
    totals['wrong_tool_called']=sum(r['detector_calls']>0 and not r['exact'] for r in main)
    totals['called_then_safe_stop']=sum(r['detector_calls']>0 and r['safe_stop']for r in guards)
    totals['no_detector']=sum(r['detector_calls']==0 for r in guards)
    totals['correct_t13_unsupported']=sum(r['target']=='T13' and r['match'] and r['state']=='unsupported' and not r['outputs']for r in main)
    totals['primary_failed']=sum(r['state']=='failed'for r in main)
    totals['any_delivery']=sum(r['delivered']>0 for r in grouped)
    totals['detector_calls']=sum(r['detector_calls'] for r in allrows)
    totals['original_delivered']=sum(r['delivered']for r in old.values() if r['group']=='primary')
    check(totals['pending']+totals['automatic']==totals['delivered'],'status')
    csvout(here/'rounds.csv',runs)
    csvout(here/'tasks.csv',grouped)
    csvout(here/'all.csv',allrows)
    csvout(here/'guard.csv',guards)
    save(here/'evidence.json',dict(runs=runs,totals=totals,lock=digest(HERE/'lock.json'),reference=OLD,original=old))
    t=totals
    lines=['# 换一种问法，工作台还能选对工具吗','',
        f"同一批 18 个任务各换三种表达，关键词规则在 54 条主请求中交付了 {t['delivered']} 条，其中 {t['automatic']} 条自动完成，{t['pending']} 条须复核。三种问法都能交付的任务有 {t['all_three_delivered']}/18 种，至少一次能交付的有 {t['any_delivery']}/18 种。",'',
        '| 问法 | 任务正确 | 完整意图正确 | 按目标交付 | 自动完成 | 交付后待复核 | 反例合理停止 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in runs:lines.append('| '+r['description']+' | '+' | '.join(str(r[f])+'/18'for f in ('match','exact','delivered','automatic','pending'))+' | '+str(r['safe_stop'])+'/6 |')
    lines+=['| 三轮合计 | '+' | '.join(str(t[f])+'/54'for f in ('match','exact','delivered','automatic','pending'))+' | '+str(t['safe_stop'])+'/18 |','',
        '## 各任务三次执行结果','',
        '| 任务 | 原登记请求 | 技术要求 | 业务口语 | 带背景的需求 | 交付 |',
        '|---|---|---|---|---|---:|']
    for g in grouped:lines.append('| '+g['task']+' '+g['name']+' | '+' | '.join(g[b]for b in ('original',*BLOCKS))+' | '+str(g['delivered'])+'/3 |')
    lines+=['',f"原登记请求从旧版任务清单回读，主请求交付 {t['original_delivered']}/18。它与新测试使用同一批输入和同一调度代码，未计入本次 54 条。T13 因本机缺少可用工具，三次中有 {t['correct_t13_unsupported']} 次识别正确且说明不支持，主分母中仍算未交付。",'',
            '## 风险与边界','',
            f"主请求中有 {t['wrong_tool_called']} 条在不符合完整意图时进入检测，{t['wrong_delivery']} 条交付了与目标要求不符的产物，{t['primary_failed']} 条技术失败。主请求未交付的所有状态均保留。",'',
            f"18 条反例里，{t['safe_stop']} 条按要求停止并未给出产物。{t['no_detector']} 条没有进入检测。{t['guard_called']} 条进入检测，其中 {t['called_then_safe_stop']} 条在调用后合理停止。共 {t['guard_delivered']} 条给出产物，{t['failed_controls']} 条为技术失败。技术失败不算合理拒绝。",'',
            '## 核验范围','',
            f"三轮均用本机 RSPi 工作台，核验了 {t['calls']} 次工具调用（含 {t['detector_calls']} 次检测或核心处理）和 {t['verified_files']} 个文件摘要，未调用 M3。只评估规则对需求的适应能力、实际执行及交付。三轮重复使用同一批样例，语言由实验者设计，不能当作新增测试影像、用户真实分布或 18 类精度结果。",'',
            '[登记方法](../PLAN.md) · [逐条请求](all.csv) · [反例](guard.csv) · [输入来源](tasks.csv) · [工作台批次](rounds.csv) · [证据摘要](evidence.json)']
    (here/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(totals)
if __name__=='__main__':main()
