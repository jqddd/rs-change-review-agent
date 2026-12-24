"""Independently audit the closed RSPi comparison. Read-only on studies and detector outputs."""
from calibrate import *
import numpy as np
FIELDS=("tp","fp","fn","tn")
FIXED=list(NAMES)
METHODS=[*FIXED,"agent","zero_shot","simple"]
DOMAINS=["levir","whu","valais","egy"]
SUPPORT=["rs_inspect_pair_grid","rs_check_image_quality","rs_review_change_mask","rs_summarize_change_statistics"]
OUT=D/"metrics"
def audit_calls(batch,n,testing,selections=None):
    folder=D/"studies"/batch/"mcp/mcp-calls"
    counts=Counter()
    time_ms=defaultdict(list)
    files=sorted(folder.glob("*.json"))
    check(len(files)==n*(8 if testing else 3),"MCP call count")
    chain=hashlib.sha256()
    for idx,p in enumerate(files,1):
        check(p.name==f"{idx:06}.json","MCP sequence gap")
        chain.update(bytes.fromhex(sha(p)))
        log=load(p);name=log["tool"]
        check(log["status"]=="ok" and name in FIXED+SUPPORT,"unexpected MCP receipt")
        check(log["service"]==NAMES.get(name,"scene_review"),"service changed")
        check(not log["result"].get("isError"),"reported failed MCP call")
        counts[name]+=1
        time_ms[name].append(log["elapsed_ms"])
    for tool in FIXED:check(counts[tool]==n+(selections[tool] if testing else 0),"detector count")
    for tool in SUPPORT:check(counts[tool]==(n if testing else 0),"support count")
    return dict(counts=dict(counts),n=len(files),digest=chain.hexdigest(),rpc_seconds={k:sum(v)/1000 for k,v in time_ms.items()})
def vector(c):return [c[f] for f in FIELDS]
def f1(a):
    t,p,n=a[...,0],a[...,1],a[...,2]
    return np.divide(2*t,2*t+p+n,out=np.full(t.shape,np.nan),where=t+n>0)
def interval(values):
    a=values[np.isfinite(values)]
    return dict(n=len(a),undefined=len(values)-len(a),low=float(np.quantile(a,.025)) if len(a) else None,
          high=float(np.quantile(a,.975)) if len(a) else None)
def bootstrap(rows,strongest,draws=5000,seed=20261223):
    # A row is a tile. In each domain, resample *parents* with replacement.
    # Reuse identical draws across all methods, including frozen counterfactuals.
    rng=np.random.default_rng(seed)
    domain_scores=[];parents={};per={}
    for g in DOMAINS:
        v=defaultdict(lambda:np.zeros((len(METHODS),4)))
        for r in rows:
            if r["domain"]!=g:continue
            v[r["parent"]]+=np.asarray([vector(r['conf'][name]) for name in METHODS])
        u=np.stack([v[k] for k in sorted(v)])
        m=len(u);parents[g]=m
        scores=[]
        for start in range(0,draws,125):
            count=rng.multinomial(m,[1./m]*m,size=min(125,draws-start))
            a=(count@u.reshape(m,-1)).reshape(len(count),len(METHODS),4)
            scores.append(f1(a))
        one=np.vstack(scores)
        per[g]={name:interval(one[:,METHODS.index("agent")]-one[:,METHODS.index(name)]) for name in FIXED}
        domain_scores.append(one)
    a=np.stack(domain_scores)
    macro=a.mean(axis=0)
    b=macro[:,METHODS.index(strongest)]
    best=macro[:,:len(FIXED)].max(axis=-1)
    analysis={}
    for n in METHODS[len(FIXED):]:
        y=macro[:,METHODS.index(n)]
        analysis[n]=dict(versus_frozen=interval(y-b),versus_reselected=interval(y-best),score=interval(y))
    # Two external domains for the LEVIR/WHU-only library.
    foreign=a[2:].mean(axis=0)
    fq=foreign[:,METHODS.index("zero_shot")]-foreign[:,:len(FIXED)].max(axis=-1)
    return dict(paired=True,seed=seed,draws=draws,parents=parents,analysis=analysis,by_domain=per,zero_foreign=interval(fq))
def timing(name,items):
    a=np.asarray(items,float)
    return dict(measure=name,n=len(a),total_seconds=float(a.sum()),mean_ms=float(a.mean()*1e3) if len(a) else None,
       median_ms=float(np.median(a)*1e3) if len(a) else None,p95_ms=float(np.quantile(a,.95)*1e3) if len(a) else None)
def average(rows):
    vals=[r["f1"] for r in rows]
    check(all(v is not None for v in vals),"no positives in a complete domain")
    return float(np.mean(vals))
def audit(batch):
    OUT.mkdir(exist_ok=True)
    b=D/"studies"/batch
    closed=load(b/"closed.json")
    spec=load(pinned(D/"protocol/cross.arm.json",closed["seal"]))
    check(load(D/"protocol/cross.testinputs.json")["items"]==spec["items"],"test identity changed")
    plan=load(pinned(D/"reference/choices.json",spec["locked"]))
    check(len(plan)==2048,"unexpected decision count")
    library=load(D/"reference/library.json")
    pinned(D/"reference/main.json",spec["memory"])
    valmeta={}
    for study,digest in library["validation_runs"].items():
        n=load(pinned(D/"studies"/study/"closed.json",digest))["count"]
        valmeta[study]=audit_calls(study,n,False)
    check(sum(v["n"] for v in valmeta.values())==2304,"validation count")
    rows=[];times=defaultdict(list);qc=[];select=[];paired=[]
    selections=Counter()
    for i,(item,row) in enumerate(jobs(batch,"test")):
        if (i+1)%128==0:print("receipts",i+1,flush=True)
        k=item["id"];g=item["domain"];parent=str(item["parent"])
        check(k not in library["ids"] and row["choice"]==plan[k]["primary"],"choice drift")
        check(set(row["order"])==set(FIXED+["agent"]),"missing live arm")
        a=row["arms"];tool=row["choice"]["tool"]
        check(a["agent"]["pixel_hash"]==a[tool]["pixel_hash"] and a["agent"]["record"]!=a[tool]["record"],"reproduction failure")
        check(np.array_equal(readmask(a["agent"]["mask"]),readmask(a[tool]["mask"])),"pixel mismatch")
        check(row["statistics"]["changed_pixels"]==a["agent"]["reported"] and row["statistics"]["valid_pixels"]==65536,"invalid statistics")
        check(row["review"]["accepted"] and row["review"]["scope"]==row["statistics"]["scope"],"inconsistent reviews")
        check(not row["geometry_verified"],"unexpected geometric inference")
        selections[tool]+=1
        choices=dict(primary=tool,**{n:plan[k][n]["tool"] for n in ("zero_shot","simple")})
        c={n:v["conf"] for n,v in a.items()}
        for method in ("zero_shot","simple"):c[method]=c[choices[method]]
        check(all(v["ignored"]==0 and sum(v.values())==65536 for v in c.values()),"unexpected pixel exclusion")
        rows.append(dict(id=k,domain=g,parent=parent,conf=c))
        paired.extend(dict(id=k,domain=g,parent=parent,method=n,**v) for n,v in c.items())
        select.append(dict(id=k,domain=g,parent=parent,**choices,choice_ms=row["choice_seconds"]*1e3,
            pixels=a["agent"]["reported"],quality=bool(row["inspection"]["quality_usable"]),ready=bool(row["ready"]),
            first_live_arm=row["order"][0],agent_seconds=a["agent"]["seconds"],total_seconds=row["total"]))
        times["visual_choice"].append(row["choice_seconds"])
        times["all_arms_and_checks"].append(row["total"])
        for n,v in a.items():
            times[n].append(v["seconds"])
            times[n+("_cold" if v["cold"] else "_warm")].append(v["seconds"])
        times["choice_and_agent"].append(row["choice_seconds"]+a["agent"]["seconds"])
    check(len(rows)==2048 and len(select)==len(plan),"wrong row count")
    calls=audit_calls(batch,len(rows),True,selections)
    tables=[];selection=[]
    for g in DOMAINS:
        rr=[r for r in rows if r["domain"]==g]
        check(len(rr)==512,"sample mismatch")
        for n in METHODS:
            counts=stack([v["conf"][n] for v in rr])
            tables.append(dict(domain=g,method=n,n=len(rr),**score(counts)))
        ss=[r for r in select if r["domain"]==g]
        for n in ["primary","zero_shot","simple"]:
            selection.append(dict(domain=g,method=n,n=len(ss),**{t:sum(r[n]==t for r in ss) for t in FIXED}))
        qc.append(dict(domain=g,n=len(ss),quality_flagged=sum(not r["quality"] for r in ss),
              zero=sum(r["pixels"]==0 for r in ss),full=sum(r["pixels"]==65536 for r in ss),ready=sum(r["ready"] for r in ss)))
    macro={n:average([r for r in tables if r["method"]==n]) for n in METHODS}
    foreign={n:average([r for r in tables if r["method"]==n and r["domain"] in ("valais","egy")]) for n in METHODS}
    strongest=max(FIXED,key=macro.get)
    boot=bootstrap(rows,strongest)
    stats=[timing(k,v) for k,v in times.items()]
    for filename,records in [("building",tables),("decisions",select),("counts",paired),("selection",selection),
                             ("timings",stats),("quality",qc)]:
        csvout(OUT/(filename+".csv"),records)
    data=dict(batch=batch,domains=DOMAINS,methods=METHODS,n=len(rows),macro=macro,external=foreign,strongest=strongest,
       advantage=macro["agent"]-macro[strongest],bootstrap=boot,calls=calls,validation=valmeta,table=tables,quality=qc,
       timings=stats,selection=selection,sealed=closed["seal"],decisions=spec["locked"],receipt=sha(b/"closed.json"),
       memory=spec["memory"],overlap=load(D/"protocol/cross.testinputs.json")["audit"],scorer=sha(Path(__file__)))
    save(OUT/"closed-study.json",data)
    print("macro",macro)
    print("top fixed",strongest,"delta",data["advantage"],"paired",boot["analysis"]["agent"])
    print("external",foreign)
    print("by domain",[(r["domain"],r["method"],pct(r["f1"])) for r in tables if r["method"] in ("agent",strongest)])
    return data
if __name__=="__main__":audit(sys.argv[1])
