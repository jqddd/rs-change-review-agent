"""Paired coverage, goal-level scoring and partial support. Local numerical records only."""
from pathlib import Path
import sys,hashlib,json,csv,collections,statistics,math
from collections import defaultdict,Counter
HERE=Path(__file__).resolve().parent;D=HERE.parent
sys.path.insert(0,str(D))
import confirm_math as cm
from confirm_math import need
def doc(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def flag(x):
    need(x in ('True','False'),'malformed flag')
    return x=='True'
def writecsv(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def dump(p,data):
    p.write_text(json.dumps(data,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
def goal_panel(rows):
    n=len(rows)
    ntrue=lambda field:sum(flag(r[field])for r in rows)
    by=defaultdict(list)
    for r in rows:by[r['task'],r['question']].append(flag(r['correct_delivery']))
    tasks=defaultdict(list)
    for (k,txt),v in by.items():tasks[k].append(statistics.fmean(v))
    a=dict(n=n,tasks=len(tasks),phrases=len(by),correct=ntrue('correct_task'),complete_intent=ntrue('correct_goal'),
           delivered=ntrue('correct_delivery'),automatic=ntrue('automatic'),
           review=sum(flag(r['correct_delivery']) and r['status']=='needs_review' for r in rows),
           wrong=ntrue('has_product')-ntrue('correct_delivery'),no_product=n-ntrue('has_product'),
           mask=ntrue('binary_available'),failures=sum(r['status']=='failed' for r in rows),
           none=sum(int(r['eligible'])==0 for r in rows),one=sum(int(r['eligible'])==1 for r in rows),
           multiple=sum(int(r['eligible'])>=2 for r in rows),calls=sum(int(r['mcps'])for r in rows),
           detectors=sum(int(r['model_calls'])for r in rows),api=sum(int(r['planner_calls']) for r in rows if r['part'].startswith('ds')),
           unique_coverage=statistics.fmean(statistics.fmean(v) for v in by.values()),
           equal_task_then_phrase=statistics.fmean(statistics.fmean(v) for v in tasks.values()),
           sim=Counter(r['selected']for r in rows if int(r['eligible'])>1),status=Counter(r['status']for r in rows))
    need(a['automatic']+a['review']==a['delivered'] and a['wrong']+a['no_product']+a['delivered']==n,'incorrect delivery count')
    return a
def paired(a,b):
    need(list(a)==list(b),'different keys/order')
    for k in a:need((a[k]['task'],a[k]['question'])==(b[k]['task'],b[k]['question']),'different prompts')
    out={}
    for attr in ('correct_task','correct_delivery','automatic','binary_available'):
        counts=Counter()
        for k in a:
            x=flag(a[k][attr]);y=flag(b[k][attr])
            counts['both' if x and y else 'neither' if not x and not y else 'only_a' if x else 'only_b']+=1
        out[attr]={s:counts[s]for s in ('both','neither','only_a','only_b')}
    out.update({k:sum(r[k]!=b[i][k]for i,r in a.items())for k in ('selected','detected','status','eligible')})
    out['shared_multi']=sum(r['candidates']==b[i]['candidates'] and int(r['eligible'])>1 for i,r in a.items())
    out['changed_multi']=sum(r['candidates']==b[i]['candidates'] and int(r['eligible'])>1 and r['selected']!=b[i]['selected']for i,r in a.items())
    out['different_choice']=[i for i,r in a.items()if r['candidates']==b[i]['candidates'] and int(r['eligible'])>1 and r['selected']!=b[i]['selected']]
    return out
def add_tiny(data,name):
    f=D/'specialist/counts.csv'
    need(sha(f)==doc(D/'specialist/evidence.json')['counts'],'wrong TinyCD file')
    subset='fresh' if name=='fresh'else 'first'
    seen=set()
    with f.open(encoding='utf-8-sig') as z:
        for row in csv.DictReader(z):
            if row['panel']!=subset:continue
            k=row['id'];dst=data[k]
            need(k not in seen and dst['domain']==row['domain'] and dst['parent']==row['parent'] and dst['pos']==int(row['pos']),'different TinyCD target')
            seen.add(k)
            for tag in cm.BASE:
                need(tuple(map(int,row[tag].split('/')))==dst['masks'][tag],'different reference grid')
            vals=tuple(map(int,row['tiny'].split('/')))
            need(len(vals)==4 and min(vals)>=0 and sum(vals)==dst['side']**2 and vals[0]+vals[2]==dst['pos'],'bad pixels')
            dst['masks']['tiny']=vals
    need(set(data)==seen,'missing TinyCD prediction')
def subgroups(data):
    result=[];winning=Counter()
    for key,v in data.items():
        if 'agent' not in v['masks']:continue
        by=defaultdict(dict)
        for item,values in v['masks'].items():by[item]=cm.score_sum(values)
        for tag in ('tiny','rules','original','table_bifa','table_cf'):
            if tag not in by:continue
            if v['pos']==0:
                label='empty_less_fp'if by['agent']['fp']<by[tag]['fp']else 'empty_more_fp'if by['agent']['fp']>by[tag]['fp']else 'empty_equal'
            else:
                x=by['agent']['f1'];y=by[tag]['f1']
                label='win'if x>y else 'loss'if x<y else 'tie'
            winning[(tag,cm.SPLITS[v['domain']],label)]+=1
    for k in sorted({(tag,g)for tag,g,z in winning}):
        result.append(dict(reference=k[0],goal=k[1],**{s:winning[*k,s] for s in ('win','tie','loss','empty_less_fp','empty_equal','empty_more_fp')}))
    return result
def sensors(folder,bank):
    records=cm.read(folder,'sensor.csv')
    sets={arm:{r['id']:r for r in records if r['arm']==arm}for arm in bank}
    wanted={k for k,row in bank['agent'].items()if row['domain'] not in cm.SPLITS}
    need(len(wanted)==494 and all(set(v)==wanted for v in sets.values()) and len(records)==494*len(bank),'sensor keys')
    out=[]
    for d in sorted(set(r['domain']for r in records)):
        keys=[k for k in bank['agent'] if k in wanted and bank['agent'][k]['domain']==d]
        for arm,items in sets.items():
            need(all(items[k]['domain']==d for k in keys),'sensor domain')
            group=[bank[arm][k]for k in keys]
            stats=goal_panel(group)
            own=[k for k in keys if flag(items[k]['scored'])]
            shared=[k for k in keys if all(flag(sets[m][k]['scored'])for m in ('agent','rules'))]
            row=dict(domain=d,arm=arm,total=len(keys),delivered=stats['delivered'],automatic=stats['automatic'],scored=len(own),both=len(shared))
            for label,ids in (('own',own),('common',shared if arm in ('agent','rules') else [])):
                vals=tuple(sum(int(items[k][f])for k in ids)for f in ('tp','fp','fn','tn'))
                row.update({label+'_'+k:v for k,v in cm.score_sum(vals).items()})
            out.append(row)
    return out
def explain(name,draws=5000):
    folder=HERE/name
    sig=doc(folder/'evidence.json')
    for title in ('requests','counts')+(('sensor',)if name=='mixed'else ()):
        need(sha(folder/(title+'.csv'))==sig[title],'changed data')
    rows=cm.parse(folder)
    add_tiny(rows,name)
    flat=cm.read(folder,'requests.csv')
    bank={arm:{r['id']:r for r in flat if r['arm']==arm} for arm in cm.VARIANTS}
    info=doc(folder/'results.json')
    need(len(flat)==3*info['contacts'] and all(len(b)==info['contacts'] for b in bank.values()),'lost requests')
    tr=bank['agent']
    total={a:goal_panel(list(g.values()))for a,g in bank.items()}
    for arm,item in total.items():
        block=info['delivery'][arm]['overall']
        need(block['correct_delivery']['n']==item['delivered']and block['automatic']['n']==item['automatic']
            and math.isclose(block['correct_delivery']['by_phrase'],item['unique_coverage']),'coverage differs')
    per=[]
    for task in sorted(set(v['task']for v in tr.values())):
        for arm,g in bank.items():
            a=goal_panel([r for r in g.values()if r['task']==task])
            per.append(dict(task=task,arm=arm,**{k:v for k,v in a.items() if k not in ('sim','status')}))
    p={arm:paired(tr,bank[arm])for arm in ('original','rules')}
    alignment=paired(bank['rules'],bank['original']) if name=='mixed'else None
    metrics={}
    for arm in cm.VARIANTS:
        relevant=(arm,'tiny',*cm.FIXED)
        base=cm.view(rows,relevant,draws)
        bound=cm.view(rows,relevant,bound=True)
        metrics[arm]=dict(support=base,full_lower=bound)
    need(info['primary']['checks']==metrics['agent']['support']['checks'],'main comparison changed')
    best=info['primary']['checks'][0]['best']
    all_fixed=[]
    for method in ('agent',*cm.FIXED,'tiny'):
        t=metrics['agent']['support']['summary'][method]
        all_fixed.append(dict(method=method,n=info['primary']['n'],macro=t['macro'],macro_iou=t['macro_iou'],micro=t['micro'],**t['by_goal']))
    w=info['primary']['summary']['agent'];b=info['primary']['summary'][best]
    bysource=[]
    for d,g in w['by_source'].items():
        bysource.append(dict(domain=d,task=cm.SPLITS[d],n=g['n'],parents=info['primary']['bootstrap']['units'][d],fixed=best,
            fixed_f1=b['by_source'][d]['f1'],**{k:v for k,v in g.items() if k!='n'}))
    history=set(sig['history_ids'])
    clean=cm.view({k:v for k,v in rows.items() if k not in history},('agent','tiny',*cm.FIXED),draws) if history else None
    need(len(history-set(rows))==0,'unexpected history outside RGB')
    count_nohistory={a:goal_panel([r for k,r in g.items() if k not in history])for a,g in bank.items()}
    sensor=sensors(folder,bank)if name=='mixed' else []
    if sensor:writecsv(folder/'sensor_summary.csv',sensor)
    writecsv(folder/'goals.csv',per)
    writecsv(folder/'fixed.csv',all_fixed)
    writecsv(folder/'source.csv',bysource)
    writecsv(folder/'duels.csv',subgroups(rows))
    result=dict(roles=sig['roles'],switches=sig['shuffle_switches'],n=info['contacts'],goals=total,by_task=per,comparisons=p,
                same_rule_check=alignment,order_differences=len(sig['order_check']),f1=metrics,without_history=clean,
                nohistory_coverage=count_nohistory,sensor=sensor,fixed=all_fixed,source=bysource)
    if draws==5000:dump(folder/'details.json',result)
    for a in ('agent','original','rules'):
        v=total[a];m=metrics[a]['support']
        print(a,'delivery',v['delivered'],'auto',v['automatic'],'off target',v['wrong'],'missing',v['no_product'],'n',m['n'],
              'f1',round(m['checks'][0]['agent'],5)if 'checks'in m else 'missing')
    return result
if __name__=='__main__':
    need(sys.argv[1]in ('fresh','mixed'),'wrong set')
    explain(sys.argv[1])
