"""Input validation and local workbench exhibits for the two active, paired studies."""
import csv,hashlib,json,shutil,sys,math
from pathlib import Path
H=Path(__file__).resolve().parent;D=H.parent
A=H/'report'
TXT={'fresh':'五类新图','mixed':'九类混排'}
SIZES={'fresh':(966,966,713,3544),'mixed':(1087,593,882,2184)}
ROLES={'fresh':{'agent':'DeepSeek 加说明与历史','original':'DeepSeek 原提示','rules':'关键词规则'},
       'mixed':{'agent':'DeepSeek 加说明与历史','rules':'同序关键词规则','original':'原分组规则核对'}}
JOBS={'fresh':{'agent':['dsfresh'],'original':['dsbase'],'rules':['nextcontrol']},
      'mixed':{'agent':['dsmix'],'original':['control','sensorcheck'],'rules':['joinedrule']}}
def must(v,msg):
    if not v:raise ValueError(msg)
def get(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def dump(f,item):f.write_text(json.dumps(item,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n')
def rows(f):
    with open(f,encoding='utf-8-sig',newline='')as stream:return list(csv.DictReader(stream))
def put(f,items):
    with open(f,'w',encoding='utf-8-sig',newline='')as out:
        w=csv.writer(out);w.writerows(items)
def pc(x):return '不可比' if x is None else f'{x:.2%}'
def pp(x):return f'{x*100:+.2f}'
def fmt(x):return f'{x:,}'
def pair(a,b):return f'{fmt(a)}/{fmt(b)}'
def cite(z):return f"{pp(z['low'])} 至 {pp(z['high'])} 个百分点"
def integrity():
    must(not (D/'deepseek/relay.json').exists(),'close the paid run first')
    m=get(H/'audit_end.json')
    v=get(H/'visible_partial.json')
    u=get(D/'deepseek/usage.json')
    w=get(D/'wording/results/evidence.json')
    mem=rows(H/'memory.csv')
    must(len(mem)==8 and len({r['job']for r in mem})==8,'incomplete memory evidence')
    must(len(m['receipts'])==len(m['batches'])==15 and m['total']['m3']==0,'wrong calls')
    for k,r in m['receipts'].items():
        must(all(v['reports'][k][j]==val for j,val in r.items()),'visible report drift')
    for r in mem:must(m['batches'][r['job']]['batch']==r['batch'],'memory job')
    must(w['lock']==sha(D/'wording/lock.json')and w['totals']['main']==54 and w['totals']['guard']==18,'incomplete wording')
    must(set(u['panels'])=={'dsprobe','dsfresh','dsmix','dsbase'} and u['totals']['maximum']<=u['cap']==10*10**8,'expense')
    return m,v,u,w,mem
def read_trial(tag,usage,receipts):
    root=H/tag
    ev=get(root/'evidence.json');det=get(root/'details.json');raw=get(root/'results.json')
    n,nrgb,changes,fixed=SIZES[tag]
    must(ev['plan']==sha(H/'PLAN.md')and ev['roles']==JOBS[tag] and ev['roles']==det['roles'],'plan')
    for k in ('counts','requests')+(('sensor',)if tag=='mixed' else ()):
        must(sha(root/(k+'.csv'))==ev[k],'CSV changed')
    must(det['n']==raw['contacts']==n and raw['n']==nrgb and det['switches']==changes and ev['equality']['independent_controls']==fixed,'coverage')
    must(det['f1']['agent']['support']['checks'][0]==raw['primary']['checks'][0] and raw['primary']['bootstrap']['draws']==5000,'primary measure')
    must(ev['overlap']==(12 if tag=='mixed'else 0),'history overlap')
    for role,jobs in JOBS[tag].items():
        stats=det['goals'][role]
        must(stats['automatic']+stats['review']==stats['delivered'] and stats['wrong']+stats['no_product']+stats['delivered']==n,'coverage sum')
        must(stats['api']==sum(usage['panels'][j]['usage']['api']for j in jobs if j in usage['panels']),'expense sum')
        for j in jobs:
            must(receipts[j]['batch']==ev['jobs'][j]['archive']['batch'],'batch mismatch')
    re=get(root/'reuse.json');s=re['count']
    must(re['planning_sha256']==sha(root/'planning.csv') and re['reference']==receipts[JOBS[tag]['agent'][0]]['batch'] and re['batch']==receipts['reuse-'+tag]['batch'],'reuse source')
    must(s['n']==n and s['added_api']==0 and s['first']+s['repeat']==n and s['observed_original_calls']==det['goals']['agent']['api'],'incorrect cache comparison')
    must(re['old_valid']==det['goals']['agent']['delivered'] and s['comparable']>=s['identical'],'cache grouping')
    return dict(det=det,raw=raw,ev=ev,repeat=re)
def exhibits(target,trials):
    sumrows=[['数据','方法','请求数','识别任务正确','按目标交付','交付率','自动完成','交付待复核','错交','无产物','不同问法等权交付率','仅一个候选','多个候选','大模型有效回复','检测器调用数']]
    tasks=[['数据','任务编号','方法','请求数','任务正确','按目标交付','自动完成','交付待复核','错交','无结果','仅一个候选','多个候选']]
    quality=[['数据','限定范围','共同图对数','方法','变化宏F1','宏IoU','五类中使用的最佳固定策略','宏F1相对最佳固定差值（百分点）','95%差值下限（百分点）','95%差值上限（百分点）']]
    plan=[['数据','请求','原规划有效回复','原任务识别','原二次选择','不同首答','后续复用','按历史排名','未能选择','复用实测新增API','假设首答在线时请求减少比例','原按目标交付','复用按目标交付','选择相同工具','可比二值图','相同二值图','核查栅格文件对','相同栅格文件对']]
    for tag,x in trials.items():
        label=TXT[tag];d=x['det'];raw=x['raw'];same=x['repeat'];s=same['count']
        for role,title in ROLES[tag].items():
            v=d['goals'][role]
            sumrows.append([label,title,v['n'],v['correct'],v['delivered'],pc(v['delivered']/v['n']),v['automatic'],v['review'],v['wrong'],v['no_product'],pc(v['unique_coverage']),v['one'],v['multiple'],v['api'],v['detectors']])
            panel=d['f1'][role]['support']
            if panel.get('checks'):
                rel=panel['checks'][0];ci=panel['bootstrap']['best']
                quality.append([label,'该方法有二值结果的光学图',panel['n'],title,pc(rel['agent']),pc(panel['summary'][role]['macro_iou']),rel['best'],pp(rel['gap']),pp(ci['low']),pp(ci['high'])])
        for k,desc in [('matched','增强与原对照共同有输出'),('keywords','增强与同序规则共同有输出')]:
            view=raw[k]
            for arm,role_name in ROLES[tag].items():
                if arm in view['summary']:
                    line=view['summary'][arm]
                    quality.append([label,desc,view['n'],role_name,pc(line['macro']),pc(line['macro_iou']),'','','',''])
        for f in d['fixed']:
            if f['method']=='agent':continue
            quality.append([label,'与增强调度可评分的同批光学图',f['n'],f['method'],pc(f['macro']),pc(f['macro_iou']),'','','',''])
        for t in d['by_task']:
            tasks.append([label,t['task'],ROLES[tag][t['arm']],*[t[k]for k in ('n','correct','delivered','automatic','review','wrong','no_product','one','multiple')]])
        calls=s['observed_original_calls']
        plan.append([label,s['n'],calls,s['n'],calls-s['n'],s['first'],s['repeat'],s['history'],s['defer'],s['added_api'],
                   pc(1-s['first']/calls) if not s['defer']else '不直接比较',same['old_valid'],s['correct_delivery'],s['same_tool'],s['comparable'],s['identical'],sum(same['artifacts'].values()),sum(same['content_equal'].values())])
    for name,content in [('summary',sumrows),('tasks',tasks),('quality',quality),('selection',plan)]:
        must(all(len(t)==len(content[0]) for t in content),'columns')
        put(target/(name+'.csv'),content)
    shutil.copyfile(D/'wording/results/tasks.csv',target/'coverage.csv')
    shutil.copyfile(H/'memory.csv',target/'timings.csv')
