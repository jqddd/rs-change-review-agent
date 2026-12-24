"""Independent offline verification from integer counts. Base calculation uses the standard library."""
import argparse,csv,json,math,statistics
from collections import defaultdict,Counter
from pathlib import Path

SOURCES=("road","land512","land256","semantic","forest","crop")
TARGETS={"道路":("road",),"综合地物":("land256","land512"),"地类语义":("semantic",),"森林":("forest",),"耕地":("crop",)}
SMALL=("land256","forest","road")
LARGE=("land512","crop","semantic")
MODELS=("agent",*(f"fixed_{n:02d}" for n in range(1,13)),"table_bifa","table_cf","strict_vote","tie_vote")
FIXED=MODELS[1:13]
def require(v,message):
    if not v:raise ValueError(message)
def read(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def readcounts(path,methods=MODELS):
    series={}
    for r in read(path):
        i,d,p,m=r["id"],r["domain"],r["parent"],r["method"]
        require(d in SOURCES and p and m in methods,"unexpected origin or method")
        z=tuple(int(r[k]) for k in ("tp","fp","fn","tn"))
        require(min(z)>=0 and sum(z)==(256 if d in SMALL else 512)**2,"wrong grid or invalid integer")
        slot=series.setdefault(i,dict(domain=d,parent=p,positives=z[0]+z[2],methods={}))
        require(slot["positives"]==z[0]+z[2] and slot["domain"]==d and slot["parent"]==p,"target drift")
        require(m not in slot["methods"],"duplicate result")
        slot["methods"][m]=z
    for k,v in series.items():
        models=v["methods"]
        require(set(models)==set(methods),"incomplete support")
        if tuple(methods)!=MODELS:continue
        g=v["domain"]
        for i,m in enumerate(FIXED):
            ref=FIXED[(i//3)*3 if g in SMALL else i%3]
            require(models[m]==models[ref],"fixed combination used an inconsistent model")
        default={"road":6,"land256":0,"land512":0,"semantic":2,"forest":9,"crop":1}[g]
        require(models["table_bifa"]==models[FIXED[default]],"given-task BiFA mismatch")
        require(models["table_cf"]==models[FIXED[3 if g=="land256" else default]],"given-task ChangeFormer mismatch")
        if g in LARGE:require(models["strict_vote"]==models["tie_vote"],"tie cannot occur")
    require({r["domain"] for r in series.values()}==set(SOURCES),"missing domain")
    return series
def ratio_f1(x):
    t,p,n,_=x
    return 2*t/(2*t+p+n) if t+n else None
def total(iterable):
    return tuple(map(sum,zip(*iterable)))
def charts(series,methods=MODELS):
    result={}
    for m in methods:
        sums={d:total(r["methods"][m] for r in series.values() if r["domain"]==d) for d in SOURCES}
        values={d:ratio_f1(z) for d,z in sums.items()}
        require(all(v is not None for v in values.values()),"at least one source has no positive reference pixels")
        by_task={task:statistics.fmean(values[src] for src in names) for task,names in TARGETS.items()}
        all_pixels=total(sums.values())
        t,p,n,u=all_pixels
        result[m]=dict(
           macro=statistics.fmean(by_task.values()),source=statistics.fmean(values.values()),
           micro=ratio_f1(all_pixels),size_256=statistics.fmean(values[g] for g in SMALL),
           size_512=statistics.fmean(values[g] for g in LARGE),
           tasks=by_task,by_source=values,fp=p,fn=n,tp=t,tn=u,
           **{"omit_"+task:statistics.fmean(s for g,s in by_task.items() if g!=task) for task in TARGETS})
    return result
def comparisons(result):
    out=[]
    for key in ("macro","size_256","size_512","source","micro",*("omit_"+x for x in TARGETS)):
        best=max(FIXED,key=lambda m:result[m][key])
        det=max(("table_cf","table_bifa"),key=lambda m:result[m][key])
        out.append(dict(test=key,agent=result["agent"][key],winner=best,value=result[best][key],
             gap=result["agent"][key]-result[best][key],table=det,known=result[det][key],
             vs_known=result["agent"][key]-result[det][key]))
    return out
def bootstrap(series,draws=5000,seed=20261223):
    import numpy as np
    rng=np.random.default_rng(seed)
    pieces={}
    for d in SOURCES:
        gr=defaultdict(list)
        for r in series.values():
            if r["domain"]==d:gr[r["parent"]].append(r["methods"])
        size=len(gr)
        rows=[[[sum(v[m][j] for v in gr[k]) for j in range(3)] for m in MODELS] for k in sorted(gr)]
        freqs=rng.multinomial(size,[1/size]*size,size=draws)
        total=np.einsum("bp,pmd->bmd",freqs,np.asarray(rows))
        t,f,n=total.transpose(2,0,1)
        with np.errstate(divide="ignore",invalid="ignore"):
            pieces[d]=np.where(t+n==0,np.nan,(2*t)/(2*t+f+n))
    tasks=[np.mean([pieces[d] for d in src],axis=0) for src in TARGETS.values()]
    metrics=np.mean(tasks,axis=0)
    def quant(x):
        x=x[np.isfinite(x)]
        if not len(x):return dict(low=None,high=None,included=0)
        lo,hi=np.percentile(x,[2.5,97.5])
        return dict(low=float(lo),high=float(hi),included=len(x))
    return dict(agent=quant(metrics[:,0]),versus_reselected=quant(metrics[:,0]-metrics[:,1:13].max(axis=1)),
                versus_reselected_table=quant(metrics[:,0]-metrics[:,13:15].max(axis=1)))
def audit(path,draws=0):
    path=Path(path)
    entries=readcounts(path/"counts.csv")
    data=charts(entries)
    checks=comparisons(data)
    if (path/"totals.csv").is_file():
        table={r["method"]:r for r in read(path/"totals.csv")}
        require(set(table)==set(MODELS),"bad totals")
        for m,z in data.items():
            for key,w in (("macro","macro_f1"),("micro","micro_f1"),("size_256","f1_256"),("size_512","f1_512")):
                require(abs(z[key]-float(table[m][w]))<1e-12,"wrong aggregate")
            for key in ("tp","fp","fn","tn"):require(int(table[m][key])==z[key],"bad count")
    result=dict(n=len(entries),sources=dict(Counter(r["domain"] for r in entries.values())),scores=data,checks=checks)
    if draws:result["bootstrap"]=bootstrap(entries,draws)
    if (path/"worst_bound_counts.csv").is_file():
        worst=readcounts(path/"worst_bound_counts.csv")
        for k in entries:require(entries[k]==worst[k],"observations changed in bound")
        for k in set(worst)-set(entries):
            t,_,_,u=worst[k]['methods']['agent'];require(t+u==0,"not an all-errors bound")
        result["bound"]=comparisons(charts(worst))[0];result["bound_n"]=len(worst)
    if (path/"matched_rule_counts.csv").is_file():
        m=("agent","rules")
        match=readcounts(path/"matched_rule_counts.csv",m)
        for k,r in match.items():
            require(entries[k]["methods"]["agent"]==r["methods"]["agent"],"common arm changed")
        result["rules"]=dict(n=len(match),scores=charts(match,m))
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",nargs="?",type=Path,default=Path(__file__).resolve().parent)
    p.add_argument("--draws",type=int,default=0,help="NumPy required to reproduce 5,000 paired resamples")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    data=audit(args.folder,args.draws)
    print(f"共同样本 {data['n']}")
    for r in data["checks"]:
        print(f"{r['test']:<12} Agent {r['agent']:.4%}  {r['winner']} {r['value']:.4%}  差 {r['gap']*100:+.4f} 个百分点")
    if args.draws:print(json.dumps(data["bootstrap"],ensure_ascii=False))
    if args.out:args.out.write_text(json.dumps(data,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
