"""Build local Chinese report from closed and independently checked RSPi jobs. No inference."""
from pathlib import Path
import sys,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prepare import *
sys.path.insert(0,str(D))
from monitor_publish import save_publication
from ds_usage import check_public
from independent import run
def md(rows):
    return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [rows[0],['---']+['---:']*(len(rows[0])-1),*rows[1:]])
def intro(x):
    v=x['raw']['primary'];c=v['checks'][0];d=x['det'];tag='fresh' if d['n']==966 else 'mixed'
    return (f"{TXT[tag]}有 {v['n']:,} 对光学图可配对评分。按需求选模的五类变化宏 F1 为 {pc(c['agent'])}，"
             f"按尺寸固定为 {pc(c['fixed'])}，差 {pp(c['gap'])} 个百分点，按母图配对重抽的 95% 区间为 {cite(v['bootstrap']['best'])}。")
def delivery(x):
    show=[['方案','任务识别正确','按目标交付','不同问法等权交付率','自动完成','交付待复核','错交','无产物']]
    for role,title in ROLES[x].items():
        s=trials[x]['det']['goals'][role]
        show.append([title,fmt(s['correct']),pair(s['delivered'],s['n']),pc(s['unique_coverage']),fmt(s['automatic']),s['review'],s['wrong'],s['no_product']])
    return md(show)
def text_material():
    # Publish only computed values. The private slide, example images and narrative are optional.
    title="跨场景对照与交付核查"
    summary=intro(trials['fresh'])
    findings=[intro(trials[tag]) for tag in TXT]
    methods=["按同一顺序核对三组任务和交付物。光学图先合并来源像素，再对来源和任务分别等权。",
             "固定组合按尺寸确定，按母图配对重抽时重新比较所有组合。"]
    limits=["九类包含开发样本。任务交付不等于分割精度。重复问法的成本只按规划次数估计。"]
    detail=[title,*methods]
    for tag in TXT:
        detail.extend(["## "+TXT[tag],intro(trials[tag]),delivery(tag)])
    return title,summary,findings,methods,limits,'\n\n'.join([*detail,*limits])+'\n'

def collect_inputs():
    global trials,frames,bill,mem,audit,w,variants
    audit,web,usage,words,mem=integrity()
    w=words['totals'];variants=words['runs']
    must(len(variants)==3 and sum(r['delivered'] for r in variants)==w['delivered'],'wording coverage')
    panels={tag:get(D/'panels'/audit['receipts'][tag]['batch']/'report/audit.json')for tag in usage['panels']}
    bill=check_public(usage,panels)
    trials={tag:read_trial(tag,usage,audit['receipts'])for tag in TXT}
    frames=get(H/'frames.json')
    must(not any(frames['intersection'].values()),'RGB duplication')
    for tag,x in trials.items():
        must(x['det']['goals']['agent']['n']==SIZES[tag][0],'sample size')
        must(frames[tag]['unique_orientation_independent']==2*SIZES[tag][1],'rotation duplicate')
        must(len(x['det']['by_task'])==(15 if tag=='fresh'else 27),'task count')
        must(x['det']['f1']['agent']['support']['n']==x['raw']['primary']['n'],'denominator')
    run(H/'numbers')
    t=D/'deepseek/dsfresh'
    must(trials['fresh']['raw']['primary']['checks']==get(t/'results.json')['primary']['checks'],'earlier case comparison changed')
    data=[H/'PLAN.md',H/'audit_end.json',H/'memory.csv',H/'frames.json',H/'history.json',H/'exact_votes.csv',
         H/'两轮工作台结果复算.zip',H/'经验库独立复算.zip',H/'规划请求复算.zip',H/'cost_numbers/totals.json',D/'wording/results/evidence.json',D/'deepseek/usage.json',
         t/'results.json',H/'prepare.py',H/'publish.py',H/'reuse_detail.py',H/'independent.py',H/'summarize.py',H/'recount.py']
    data+=[H/tag/key for tag in trials for key in ('details.json','replay.json','evidence.json','results.json','reuse.json','planning.csv')]
    return {str(p.relative_to(D)):sha(p)for p in data}
def assemble(write=False):
    pins=collect_inputs()
    title,summary,findings,methods,limits,detail=text_material()
    batch=hashlib.sha256(json.dumps(pins,sort_keys=True).encode()).hexdigest()[:16]
    folder=H/('.prepare-'+batch)
    folder.mkdir(exist_ok=True)
    exhibits(folder,trials)
    dump(folder/'evidence.json',dict(batch=batch,files=pins,tasks={k:v['task']for k,v in audit['receipts'].items()}))
    dump(folder/'audit.json',dict(verified=audit['total'],calls=bill,wording=w,
          statistics={t:dict(checks=x['raw']['primary']['checks'][0],interval=x['raw']['primary']['bootstrap']['best'],
          fixed=x['ev']['fixed_models'],reuse=x['repeat']['count'],sensors=x['det']['sensor'])for t,x in trials.items()}))
    items=['summary.csv','quality.csv','tasks.csv','coverage.csv','selection.csv','timings.csv','evidence.json','audit.json']
    verification=f"工作台中 {len(audit['receipts'])} 份独立回执和相应的工具调用、产物及统计已经核对。汇总批次 {batch}。"
    save_publication(folder,batch,summary,findings,methods,limits,items,detail,verification,title)
    keys=[*items,'report-detail.md','publication.json']
    for name in keys:
        blob=(folder/name).read_bytes()
        must(all(b not in blob for b in (b'/Users/',b'127.0.0.1',b'api_key',b'Bearer ',b'DEEPSEEK_',b'OPENAI_',b'file://',b'raw_response')),'sensitive path or credential field')
    seal=dict(batch=batch,files={k:sha(folder/k)for k in keys})
    print(batch,summary,flush=True)
    print('Validated local staging',folder.name,len(keys),'files')
    if write:
        if A.exists():
            must(seal==get(H/'seal.json')and all(sha(A/k)==h for k,h in seal['files'].items()),'final report already exists')
        else:
            must(not (H/'seal.json').exists(),'unexpected seal')
            folder.rename(A);dump(H/'seal.json',seal)
        print('ready for local workbench',batch)
if __name__=='__main__':
    must(sys.argv[1:]in ([],['--publish']),'preview or publish')
    assemble('--publish' in sys.argv)
