"""Independent, offline arithmetic for the second mixed experiment (CSV input, no model)."""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import fmean
import math,sys,csv,json
SPLITS={"road":"道路","land256":"综合地物","land512":"综合地物","semantic":"地类语义",
        "forest":"森林","forest480":"森林","crop":"耕地"}
SMALL=("road","land256","forest","forest480")
BASE=tuple(f"fixed_{i:02d}" for i in range(1,13))
TABLES=("table_bifa","table_cf")
VOTING=("strict_vote","tie_vote")
FIXED=(*BASE,*TABLES,*VOTING)
VARIANTS=("original","agent","rules")
OTHER=("contract_bifa","contract_cf")
PRIORITY=tuple(dict.fromkeys(SPLITS.values()))
def need(test,msg):
    if not test:raise ValueError(msg)
def read(folder,name):
    with (Path(folder)/name).open(encoding="utf-8-sig",newline="") as stream:return list(csv.DictReader(stream))
def plus(counts):
    return tuple(map(sum,zip(*counts,strict=True)))
def f1(values):
    t,f,n,u=values
    return 2*t/(2*t+f+n) if t+n else None
def rate(a,b):return a/b if b else None
def parse(path):
    keep={}
    for r in read(path,"counts.csv"):
        d,m,k,p=r["domain"],r["method"],r["id"],r["parent"]
        need(d in SPLITS and m in (*FIXED,*VARIANTS,*OTHER) and k and p,"invalid score row")
        t,f,n,u=(int(r[i]) for i in ("tp","fp","fn","tn"))
        side=256 if d in SMALL else 512
        need(min(t,f,n,u)>=0 and t+f+n+u==side**2,"invalid common grid")
        slot=keep.setdefault(k,dict(domain=d,parent=p,side=side,pos=t+n,masks={}))
        need((d,p,t+n)==(slot["domain"],slot["parent"],slot["pos"]) and m not in slot["masks"],"target or method mismatch")
        slot["masks"][m]=(t,f,n,u)
    for k,s in keep.items():
        m=s["masks"];d=s["domain"]
        need(set(FIXED)<=set(m),"missing control")
        need(all((a in m)==("agent" in m) for a in OTHER),"changed contribution support")
        for i,label in enumerate(BASE):
            j=(i//3)*3 if d in SMALL else i%3
            need(m[label]==m[BASE[j]],"switched a fixed detector")
        once={"road":6,"land256":0,"land512":0,"semantic":2,"forest":9,"forest480":9,"crop":1}[d]
        need(m["table_bifa"]==m[BASE[once]] and m["table_cf"]==m[BASE[3 if d=="land256" else once]],"task table changed")
        if d not in SMALL:need(m["strict_vote"]==m["tie_vote"],"three-model vote tie")
        for arm in (*VARIANTS,*OTHER):
            if arm in m:need(m[arm] in [m[b] for b in BASE],"output not among verified predictions")
    return keep
def domain_order(data):
    used={r["domain"] for r in data.values()}
    return tuple(d for d in SPLITS if d in used)
def score_sum(mat):
    tp,fp,fn,tn=mat
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,f1=f1(mat),iou=rate(tp,tp+fp+fn),precision=rate(tp,tp+fp),recall=rate(tp,tp+fn))
def mean(values):
    values=list(values)
    return fmean(values) if values and None not in values else None
def by_target(group,metric="f1",domains=None):
    return {task:mean(row[metric] for d,row in group.items() if SPLITS[d]==task and (domains is None or d in domains))
       for task in PRIORITY if any(SPLITS[d]==task and (domains is None or d in domains) for d in group)}
def describe(series,domains,method):
    by=defaultdict(list)
    for r in series:by[r["domain"]].append(r["masks"][method])
    out={s:dict(n=len(by[s]),**score_sum(plus(by[s]))) for s in domains}
    targets=by_target(out)
    pooled=score_sum(plus(r["masks"][method] for r in series))
    sizes={}
    for name,side in (("size256",256),("size512",512)):
        selected=[s for s in domains if (256 if s in SMALL else 512)==side]
        sizes[name]=mean(by_target(out,domains=selected).values())
    return dict(macro=mean(targets.values()),micro=pooled["f1"],source=mean(g["f1"]for g in out.values()),
        macro_iou=mean(by_target(out,"iou").values()),pooled=pooled,by_source=out,by_goal=targets,**sizes,
        **{"omit_"+t:mean(v for g,v in targets.items() if g!=t) for t in targets})
def interval(values):
    import numpy as np
    finite=values[np.isfinite(values)]
    if not len(finite):return dict(included=0,low=None,high=None)
    lo,hi=np.quantile(finite,[.025,.975])
    return dict(included=len(finite),low=float(lo),high=float(hi))
def resample(series,domains,arms,draws,seed):
    import numpy as np
    stat=np.zeros((draws,len(arms)),float)
    rng=np.random.default_rng(seed)
    sizes=Counter(SPLITS[d] for d in domains)
    units={}
    for d in domains:
        packs=defaultdict(lambda:np.zeros((len(arms),3),dtype=np.int64))
        for r in series:
            if r["domain"]==d:
                packs[r["parent"]]+=np.asarray([r["masks"][t][:3] for t in arms],np.int64)
        blocks=np.stack([packs[p] for p in sorted(packs)])
        size=len(blocks);units[d]=size
        for start in range(0,draws,160):
            n=min(160,draws-start)
            ix=rng.integers(0,size,(n,size))
            sums=blocks[ix].sum(axis=1)
            t,f,q=np.moveaxis(sums,-1,0)
            with np.errstate(divide="ignore",invalid="ignore"):
                stat[start:start+n]+=np.where(t+q>0,2*t/(2*t+f+q),np.nan)/(len(sizes)*sizes[SPLITS[d]])
    base=stat[:,0]
    out=dict(draws=draws,seed=seed,units=units,agent=interval(base),
        paired={key:interval(base-stat[:,j]) for j,key in enumerate(arms) if j})
    for key,types in (("best",BASE),("table",TABLES),("vote",VOTING)):
        if set(types)<=set(arms):out[key]=interval(base-stat[:,[arms.index(t) for t in types]].max(1))
    return out
def view(rows,arms,draws=0,bound=False,seed=20261224):
    series=[]
    domains=domain_order(rows)
    for k,v in rows.items():
        missing=set(arms)-set(v["masks"])
        if missing:
            if not bound:continue
            need(missing<=set(VARIANTS+OTHER),"unavailable fixed predictor")
            worst=(0,v["side"]**2-v["pos"],v["pos"],0)
            v=dict(v,masks={**v["masks"],**{key:worst for key in missing}})
        series.append(v)
    n=len(series)
    counted=Counter(r["domain"] for r in series)
    result=dict(n=n,counts=dict(counted),missing=len(rows)-n,bound=bound)
    if len(counted)!=len(domains):
        result.update(undefined=[d for d in domains if d not in counted])
        return result
    scores={m:describe(series,domains,m) for m in arms}
    result["summary"]=scores
    if any(v["macro"] is None for v in scores.values()):
        result["undefined"]=[d for d,v in scores[arms[0]]["by_source"].items() if v["f1"] is None]
        return result
    if set(FIXED)<=set(arms):
        checks=[]
        for tag in ("macro","micro","source","size256","size512",*("omit_"+t for t in PRIORITY)):
            chosen=max(BASE,key=lambda m:scores[m][tag])
            manual=max(TABLES,key=lambda m:scores[m][tag])
            vote=max(VOTING,key=lambda m:scores[m][tag])
            a=scores[arms[0]][tag]
            checks.append(dict(metric=tag,agent=a,best=chosen,fixed=scores[chosen][tag],gap=a-scores[chosen][tag],
              manual=manual,table=scores[manual][tag],vote=vote,voting=scores[vote][tag]))
        result["checks"]=checks
    if len(arms)>1:result["versus"]={m:scores[arms[0]]["macro"]-scores[m]["macro"]for m in arms[1:]}
    if draws:result["bootstrap"]=resample(series,domains,arms,draws,seed)
    return result
def rates(records):
    def summarize(rows):
        z={}
        for field in ("correct_task","correct_delivery","automatic","binary_available"):
            group=defaultdict(list);wording=defaultdict(list)
            for r in rows:
                need(r[field] in ("True","False"),"invalid flag")
                value=r[field]=="True"
                group[r["task"]].append(value)
                wording[r["task"],r["question"]].append(value)
            yes=sum(sum(a) for a in group.values())
            z[field]=dict(n=yes,requests=len(rows),raw=yes/len(rows),goals=len(group),phrases=len(wording),
                      by_task=fmean(fmean(a) for a in group.values()),by_phrase=fmean(fmean(a) for a in wording.values()))
        return z
    arms=defaultdict(list)
    for r in records:arms[r["arm"]].append(r)
    need(set(arms)==set(VARIANTS),"wrong arms")
    ref={r["id"]:(r["question"],r["task"],r["domain"]) for r in arms["agent"]}
    for arm,rr in arms.items():
        need({r["id"]:(r["question"],r["task"],r["domain"]) for r in rr}==ref and len(rr)==len(ref),"not paired")
    result={}
    for arm,rr in arms.items():
        tasks=sorted(set(r["task"] for r in rr))
        result[arm]=dict(overall=summarize(rr),tasks={t:summarize([r for r in rr if r["task"]==t]) for t in tasks},
           status=dict(Counter(r["status"] for r in rr)),multi=sum(int(r["eligible"])>1 for r in rr),
           multi_choices=dict(Counter(r["selected"] for r in rr if int(r["eligible"])>1)),
           single=sum(int(r["eligible"])==1 for r in rr),none=sum(int(r["eligible"])==0 for r in rr),
           selected=dict(Counter(r["selected"] or "none" for r in rr)),detector_calls=sum(int(r["model_calls"]) for r in rr))
    return result
def summarize(folder,draws=5000):
    folder=Path(folder)
    data=parse(folder);records=read(folder,"requests.csv")
    delivery=rates(records)
    just=[r for r in records if r["domain"] in SPLITS]
    need(len(just)==3*len(data),"wrong RGB count")
    need({SPLITS[r["domain"]] for r in data.values()}==set(PRIORITY),"missing target")
    for r in just:
        v=data[r["id"]]
        need(v["domain"]==r["domain"] and (r["arm"] in v["masks"])==(r["binary_available"]=="True"),"coverage different from scores")
    return dict(n=len(data),contacts=len(records)//3,delivery=delivery,rgb=rates(just),
       primary=view(data,("agent",*FIXED,*OTHER),draws),lower=view(data,("agent",*FIXED),bound=True),
       original=view(data,("original",*FIXED)),matched=view(data,("agent","original",*OTHER),draws),
       keywords=view(data,("agent","rules"),draws),all_available=view(data,("agent","original","rules",*FIXED)))
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("dir",type=Path,nargs="?",default=Path(__file__).resolve().parent)
    p.add_argument("--bootstrap",action="store_true")
    opts=p.parse_args()
    doc=summarize(opts.dir,5000 if opts.bootstrap else 0)
    panel=doc["primary"];row=panel["checks"][0]
    print(f'RGB {doc["n"]}，共同结果 {panel["n"]}，改进调度 {row["agent"]:.4%}，尺寸固定 {row["fixed"]:.4%}，相差 {row["gap"]*100:+.3f} 个百分点')
    if opts.bootstrap:print(panel["bootstrap"]["best"])
