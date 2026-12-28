"""Strict paired reanalysis of the still-authorised arms. No inference or network."""
import json,sys,collections,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from monitor_score import D,approved_weights,check,Archive,load,sha,counters,csvout,save,np,semantic_metrics,method_desc,COMBOS
from confirm_eval import count_rgb,count_sensor
import confirm_math as cm
import ds_readback,paired_publish,confirm_publish
from verify_mixed import check_workbench
from verify_followup import directory
import policy_compare
from collections import Counter,defaultdict
GROUPS={
 'fresh':{'agent':['dsfresh'],'original':['dsbase'],'rules':['nextcontrol']},
 'mixed':{'agent':['dsmix'],'original':['control','sensorcheck'],'rules':['joinedrule']}}
KEYS={'control':'mixedrule','sensorcheck':'georule'}
SIZES={'fresh':966,'mixed':1087}
FIELDS=('task','detected','correct_task','correct_goal','eligible','candidates','selected','status','reason','has_product','correct_delivery','automatic','binary_available','mcps','model_calls')
def aligned(name):
    groups=GROUPS[name]
    catalog=None
    for role,arms in groups.items():
        keys=[]
        for tag in arms:
            job=KEYS.get(tag,tag)
            part=load(D/'protocol'/(job+'.entries.json'))
            cfg=load(D/'protocol'/(job+'.job.json'))
            check(cfg['mode']==('deepseek'if tag.startswith('ds') else 'rules'),'unapproved arm')
            check(cfg['entries']==sha(D/'protocol'/(job+'.entries.json')),'inputs changed')
            if catalog is None:
                catalog=part
                order=cfg['order']
                check(len(order)==SIZES[name]==len(set(order))==len(catalog),'bad sample size')
            check(cfg['order']==[k for k in order if k in part],'order mismatch')
            check(part=={k:catalog[k] for k in cfg['order']},'inputs differ')
            keys+=cfg['order']
        check(len(set(keys))==len(keys)==len(order),'missing or repeated key')
    return order
def closed(tag,refs):
    check(tag in {t for g in GROUPS.values()for arms in g.values()for t in arms},'unapproved job')
    if tag.startswith('ds'):
        rec=ds_readback.proof(tag)
        ar,bill=ds_readback.verify(rec['batch'])
        check(ar.name==tag and ar.mode=='deepseek' and bill==load(ar.base/'report/audit.json'),'provider drift')
        check(ar.cfg['variant']==('original' if tag=='dsbase'else 'assisted'),'treatment differs')
    else:
        if tag in KEYS:rec=check_workbench([tag])[tag]
        elif tag=='joinedrule':rec=paired_publish.proof(tag)
        else:rec=confirm_publish.proof(tag)
        ar=Archive(rec['batch'],refs).verify()
        check(ar.name==KEYS.get(tag,tag) and ar.mode=='rules','not the registered keyword run')
        if tag=='nextcontrol':
            check(ar.fixed and ar.release==sha(D/'confirmation/release.json'),'wrong control')
            check(confirm_publish.check_context(ar)==load(ar.base/'report/audit.json')['context'],'control changed')
        if tag=='joinedrule':
            check(not ar.fixed and ar.release==sha(D/'paired/release.json'),'wrong run')
            check(paired_publish.extra_prompts(ar)==load(ar.base/'report/audit.json')['calls']=={},'unexpected context')
        bill=None
    check(ar.evidence()==load(ar.base/'report/evidence.json'),'audit mismatch for '+tag)
    return ar,dict(web=rec,usage=bill,archive=ar.evidence())
def paired(name):
    order=aligned(name)
    refs=approved_weights()
    runs={};traces={}
    for tags in GROUPS[name].values():
        for t in tags:
            runs[t],traces[t]=closed(t,refs)
            print(t,'validated',len(runs[t].order),flush=True)
    agent=runs[GROUPS[name]['agent'][0]]
    answers=agent.answers()
    check(agent.order==order,'bad registration')
    records={};data={};flat=[]
    for role,members in GROUPS[name].items():
        rows={};md={}
        for tag in members:
            ar=runs[tag]
            check(ar.order==[k for k in order if k in ar.catalog] and ar.catalog=={k:agent.catalog[k]for k in ar.order},'catalog/order drift')
            check(ar.answers()=={k:answers[k]for k in ar.order},'truth drift')
            check(not (rows.keys()&ar.rows.keys()),'duplicate row')
            stats,_,_=counters(ar,ar.answers())
            for line in stats:
                k=line['id']
                folder=ar.base/'live'/k
                prompts=load(folder/'planner.json')
                types=load(folder/'prompt-evidence.json')if tag.startswith('ds') else []
                check(prompts[0]['mode']==ar.mode and all(l['mode']==ar.mode for l in prompts),'planner changed')
                if role!='agent':
                    base=load(agent.base/'live'/k/'planner.json')[0]
                    check(base['data']==prompts[0]['data'],'different user prompt')
                    if name=='fresh' and role=='original':
                        check(base['prompt_sha256']==prompts[0]['prompt_sha256'],'different base prompt')
                md[k]=dict(arm=role,part=tag,job=ar.name,prompts=','.join(v['type'] for v in types),
                           planner_calls=len(prompts),**line)
            rows.update(ar.rows)
        check(set(order)==set(md)==set(rows),'unpaired')
        data[role]=md;records[role]=rows
        flat.extend(dict(mixed_index=i,**md[k]) for i,k in enumerate(order,1))
    if name=='mixed':
        # count_rgb expects independent fixed predictions under the "rules" key.
        # Only join immutable controls by verified key, never replace the live decision.
        for k in order:
            check(not records['rules'][k]['controls'],'unexpected joinedrule controls')
            records['rules'][k]=dict(records['rules'][k],controls=records['original'][k]['controls'])
    return order,answers,traces,records,data,flat
def evaluate(name):
    check(not (D/'deepseek/relay.json').exists(),'close authorised calls before final audit')
    out=HERE/name;out.mkdir(exist_ok=True)
    check(not (out/'results.json').exists(),'closed result already exists')
    order,answers,evidence,rows,data,flat=paired(name)
    guesses=[];sensor=[];cc=Counter()
    sem=defaultdict(lambda:defaultdict(lambda:np.zeros((7,7),np.int64)))
    for i,k in enumerate(order,1):
        src=answers[k]
        if src['domain']in cm.SPLITS:count_rgb(src,k,data,rows,guesses,sem,cc)
        else:
            check(name=='mixed','sensor in fresh')
            count_sensor(src,k,data,rows,sensor,cc)
        if i%200==0:print('Counted',i,flush=True)
    csvout(out/'requests.csv',flat)
    csvout(out/'counts.csv',guesses)
    if sensor:csvout(out/'sensor.csv',sensor)
    checked=cm.summarize(out,5000)
    check(checked['contacts']==len(order) and checked['primary']['n']==cc['identical_agent'],'missing mask')
    for role in GROUPS[name]:
        check(checked['rgb'][role]['overall']['binary_available']['n']==cc['identical_'+role],'unequal support')
    overlap=set(order)&set(load(D/'confirmation/history.json')['ids'])
    changed=[]
    if name=='mixed':
        for k in order:
            x,y=data['rules'][k],data['original'][k]
            diff=[col for col in FIELDS if x[col]!=y[col]]
            if diff:changed.append(dict(id=k,fields=diff,joined={c:x[c] for c in diff},separate={c:y[c] for c in diff}))
    info=dict(name=name,roles=GROUPS[name],jobs=evidence,overlap=len(overlap),history_ids=sorted(overlap),equality=dict(cc),
        shuffle_switches=sum(answers[k]['task']!=answers[j]['task'] for k,j in zip(order,order[1:])),
        order_check=changed,counts=sha(out/'counts.csv'),requests=sha(out/'requests.csv'),sensor=sha(out/'sensor.csv')if sensor else None,
        semantic={m:{k:semantic_metrics(v,list(range(7))) for k,v in s.items()} for m,s in sem.items()},
        plan=sha(HERE/'PLAN.md'),code=sha(Path(__file__)),fixed_models={k:list(v)for k,v in COMBOS.items()})
    save(out/'evidence.json',info)
    save(out/'results.json',checked)
def verify(name):
    out=HERE/name
    info=load(out/'evidence.json')
    check(info['name']==name and info['roles']==GROUPS[name] and info['plan']==sha(HERE/'PLAN.md'),'study changed')
    if name=='mixed':check(info['sensor']==sha(out/'sensor.csv'),'sensors changed')
    res=directory(out,'fresh' if name=='fresh' else 'development',5000)
    print('delivered', {a:t['overall']['correct_delivery']['n'] for a,t in res['delivery'].items()})
    p=policy_compare
    forms=p.vocabulary(p.B/'forms.json')
    replay=p.calc(out,forms,load(D/'confirmation/history.json'),5000)
    dest=out/'replay.json'
    if dest.exists():check(replay==load(dest),'policy changed')
    else:save(dest,replay)
    if name=='fresh':check(replay==load(p.B/'dsfresh.json'),'historical policy differs')
    return res
if __name__=='__main__':
    if sys.argv[1]=='--plan':
        for group in GROUPS: print(group,len(aligned(group)))
    else:
        mode=sys.argv[1]
        check(mode in GROUPS,'invalid group')
        if '--verify' not in sys.argv:evaluate(mode)
        verify(mode)
