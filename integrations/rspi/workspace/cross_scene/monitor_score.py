"""Compare shuffled, same-query monitoring requests on hashes of verified native masks only."""
from monitor_audit import *
from itertools import product
import csv
from evaluation.core import semantic_metrics
from seal_tasks import MAIN
COMBOS={f"fixed_{n:02d}":x for n,x in enumerate(product(COMPETITORS[256],COMPETITORS[512]),1)}
TABLE=("table_bifa","table_cf")
VOTES=("strict_vote","tie_vote")
METHODS=("agent",*COMBOS,*TABLE,*VOTES)
METRICS=("f1","iou","precision","recall")
FIELDS=("tp","fp","fn","tn")
WEIGHTS=np.array([.2,.1,.1,.2,.2,.2])
def table(domain,land256=BIFA):
    return dict(road=ROAD,land256=land256,land512=DS,semantic=SEG,forest=TREES,crop=CROP,scaled=TREES)[domain]
def method_desc(method):
    if method in COMBOS:return " / ".join(NAMES[m] for m in COMBOS[method])
    return {"agent":"混合需求自主选模","table_bifa":"给定任务类别的固定表 · BiFA","table_cf":"给定任务类别的固定表 · ChangeFormer",
       "strict_vote":"全模型严格多数","tie_vote":"全模型平票也报变化","rules":"固定关键词分流"}[method]
def combined(domain,sz,masks):
    c={name:masks[tools[0 if sz==256 else 1]] for name,tools in COMBOS.items()}
    c.update(table_bifa=masks[table(domain)],table_cf=masks[table(domain,CF)])
    votes=np.stack(list(masks.values())).sum(axis=0)
    c.update(strict_vote=(votes*2>len(masks)).astype("u1"),tie_vote=(votes*2>=len(masks)).astype("u1"))
    return c
def counts_vec(a,b):
    v=conf(a,b)
    return np.asarray([v[k] for k in FIELDS],np.int64)
def metric(v):return score({k:int(d) for k,d in zip(FIELDS,v)})
def f1(u):
    a,b,c=u[...,0],u[...,1],u[...,2]
    return np.divide(2*a,2*a+b+c,out=np.full(a.shape,np.nan,dtype=float),where=a+c>0)
def ci(y):
    ok=y[np.isfinite(y)]
    return dict(included=len(ok),undefined=len(y)-len(ok),low=float(np.quantile(ok,.025)) if len(ok) else None,
           high=float(np.quantile(ok,.975)) if len(ok) else None)
def combine(arr):
    return np.einsum("i,i...->...",WEIGHTS,arr)
def paired(data,top,draws=5000,seed=20261223):
    rng=np.random.default_rng(seed)
    distributions=[];units={}
    for domain in MAIN:
        parents=defaultdict(lambda:np.zeros((len(METHODS),4)))
        for row in data:
            if row["domain"]==domain:parents[row["parent"]]+=row["counts"]
        counts=np.stack([parents[k] for k in sorted(parents)])
        m=len(counts);units[domain]=m
        probs=rng.multinomial(m,np.full(m,1/m),size=draws)
        results=(probs@counts.reshape(m,-1)).reshape(draws,len(METHODS),4)
        distributions.append(f1(results))
    matrix=np.stack(distributions)
    all_scores=combine(matrix)
    best=all_scores[:,1:1+len(COMBOS)].max(1)
    point=all_scores[:,0]
    intervals={n:ci(point-all_scores[:,i]) for i,n in enumerate(METHODS) if i}
    return dict(bootstrap="paired, parent within dataset, percentile 95%",draws=draws,seed=seed,units=units,agent=ci(point),
             versus_static_best=ci(point-all_scores[:,METHODS.index(top)]),versus_reselected=ci(point-best),
             versus_reselected_table=ci(point-np.max(all_scores[:,[METHODS.index(n) for n in TABLE]],axis=1)),
             versus_each=intervals,by_domain={domain:ci(s[:,0]-s[:,METHODS.index(top)]) for domain,s in zip(MAIN,matrix)})
def agg(rows):
    by_domain=[];matrix=[]
    for d in MAIN:
        v=np.stack([r["counts"] for r in rows if r["domain"]==d])
        scores=[metric(z) for z in v.sum(0)]
        matrix.append([s['f1'] for s in scores])
        by_domain.extend(dict(domain=d,method=n,n=len(v),**m) for n,m in zip(METHODS,scores))
    a=np.asarray(matrix,dtype=float)
    check(np.isfinite(a).all(),"missing positive labels in a complete domain")
    overall=combine(a)
    index=int(np.argmax(overall[1:1+len(COMBOS)]))+1
    best=METHODS[index]
    summary=[]
    total=np.stack([r["counts"] for r in rows]).sum(0)
    macro_iou=combine(np.array([[r["iou"] for r in by_domain if r["domain"]==d] for d in MAIN]))
    for i,n in enumerate(METHODS):
        m=metric(total[i])
        summary.append(dict(method=n,description=method_desc(n),macro_f1=float(overall[i]),macro_iou=float(macro_iou[i]),
                f1_256=float(a[[0,2,4],i].mean()),f1_512=float(a[[1,3,5],i].mean()),micro_f1=m['f1'],
                false_pixels=m["fp"]+m["fn"],**{k:m[k] for k in FIELDS}))
    return by_domain,summary,best
def semantic(labels,outputs):
    stats={}
    for key,obj in labels.items():
        y=readmask(pinned(Path(obj["path"]),obj["sha256"])).astype(np.int64)
        a=readmask(outputs[key])
        check(a.shape==y.shape and np.isin(a,range(7)).all() and np.isin(y,range(7)).all(),"invalid semantic grid")
        stats[key]=np.bincount((y*7+a).ravel(),minlength=49).reshape(7,7)
    return stats
def counters(arc,truth):
    decisions=[];services=defaultdict(list)
    for i,k in enumerate(arc.order,1):
        a=truth[k];r=arc.rows[k];q=arc.catalog[k]
        d=r["live"];tool,outputs=live(r)
        intent=d["intent"] or {}
        task=intent.get('task','unknown');op=intent.get("operation");req=intent.get("requirement")
        goal=task==a["task"] and op=="detect" and req=="standard"
        ds=d["deliveries"];choices=d["precheck"]
        n=len(choices[0]) if choices else 0
        prompts=load(arc.base/"live"/k/"planner.json")
        rpc=sum(c["seconds"] for c in d["calls"])
        plan=sum(c["seconds"] for c in prompts)
        for c in d["calls"]:services[c["tool"]].append(c["seconds"])
        branch_calls=sum(c["tool"] not in STAGES for c in d['calls'])
        decisions.append(dict(order=i,id=k,question=q["question"],domain=a["domain"],source=a["source"],task=a["task"],detected=task,
             correct_task=task==a["task"],correct_goal=goal,eligible=n,candidates=" | ".join(choices[0]) if choices else "",
             selected=tool or "",status=d["status"],reason=d["reason"],has_product=bool(ds),
             correct_delivery=bool(goal and ds),automatic=bool(goal and ds and d["status"]=="completed"),
             binary_available="mask_label" in outputs,model_calls=branch_calls,mcps=len(d["calls"]),
             plan_seconds=plan,rpc_seconds=rpc,receipt=arc.closed["receipts"][k]))
    counts={key:sum(r[key] for r in decisions) for key in ("correct_task","correct_goal","has_product","correct_delivery","automatic","binary_available","mcps","model_calls","plan_seconds","rpc_seconds")}
    counts.update(total=len(decisions),changes=sum(a["task"]!=b["task"] for a,b in zip(decisions,decisions[1:])),
           multi=sum(r["eligible"]>1 for r in decisions),one=sum(r["eligible"]==1 for r in decisions),none=sum(r["eligible"]==0 for r in decisions),
           model_choices=dict(Counter(r["selected"] or "none" for r in decisions)))
    by_domain=[]
    for d in sorted(set(r["domain"] for r in decisions)):
        subset=[r for r in decisions if r["domain"]==d]
        by_domain.append(dict(domain=d,n=len(subset),tasks=sum(r["correct_task"] for r in subset),
          delivered=sum(r["correct_delivery"] for r in subset),automatic=sum(r["automatic"] for r in subset),
          multiple=sum(r["eligible"]>1 for r in subset)))
    return decisions,dict(counts,by_domain=by_domain),services
def mask_for(row):
    tool,evidence=live(row)
    if not tool or "mask_label" not in evidence:return None
    return verify_mask(evidence["mask_label"])
def as_matrix(count):
    return {k:int(v) for k,v in zip(FIELDS,count)}
def fixed_set(row):
    return {t:verify_mask(rec["outputs"]["mask_label"]) for t,rec in row["controls"].items() if rec["ok"]}
def timed(tool,seconds,role):
    x=np.asarray(seconds)
    return dict(role=role,tool=tool,count=len(x),seconds=float(x.sum()),first_seconds=float(x[0]),mean=float(x.mean()),
             median=float(np.median(x)),p95=float(np.quantile(x,.95)),warm_mean=float(x[1:].mean()) if len(x)>1 else None)
def paired_support_summary(pairs):
    if not pairs or {r["domain"] for r in pairs}!=set(MAIN):return dict(n=len(pairs))
    totals=np.stack([np.stack([r["counts"] for r in pairs if r["domain"]==g]).sum(0) for g in MAIN])
    scores=combine(f1(totals))
    return dict(n=len(pairs),agent=float(scores[0]) if np.isfinite(scores[0]) else None,
          rule=float(scores[1]) if np.isfinite(scores[1]) else None)
def evaluate(local,fixed):
    refs=approved_weights()
    ar=Archive(local,refs).verify()
    base=Archive(fixed,refs).verify()
    check(ar.mode=="local" and base.mode=="rules" and base.fixed and not ar.fixed,"bad comparator roles")
    check(ar.order==base.order and ar.cfg['entries']==base.cfg['entries'] and ar.cfg["evidence_key"]==base.cfg["evidence_key"],"different task sequences")
    q=ar.answers();check(q==base.answers() and len(q)==593 and set(x["domain"] for x in q.values())==set(MAIN),"wrong data")
    out=D/"metrics"/"monitoring"/local;out.mkdir(parents=True,exist_ok=True)
    agent,ainfo,atime=counters(ar,q);rule,rinfo,rtime=counters(base,q)
    csvout(out/"decisions.csv",agent);csvout(out/"rules.csv",rule)
    # Operators never receive target files. Read labels only after both receipts have passed.
    checked=0;missing=[];counts=[];lower=[];rules=[];raw=[];sm=defaultdict(lambda:np.zeros((7,7),np.int64))
    ss=0;ftimes=defaultdict(list);rulemiss=0;timings=[]
    for j,k in enumerate(ar.order):
        x=q[k];g=x["domain"];size=x["size"]
        y=readmask(pinned(Path(x['target']),x["target_sha256"]))
        check(y.shape==(size,size) and np.isin(y,[0,1]).all(),"unexpected common mask")
        fixed_row=base.rows[k];agent_row=ar.rows[k]
        masks=fixed_set(fixed_row)
        for n,item in fixed_row["controls"].items():ftimes[n].append(item["seconds"])
        for r in (agent_row,fixed_row):
            t,p=live(r)
            if t in masks:
                check(np.array_equal(masks[t],verify_mask(p["mask_label"])),"live detector changed across strategies")
                checked+=1
        ma=mask_for(agent_row);mr=mask_for(fixed_row)
        if mr is None:rulemiss+=1
        if ma is not None and mr is not None:
            rules.append(dict(id=k,domain=g,parent=x["parent"],counts=np.stack([counts_vec(z,y) for z in [ma,mr]])))
        if ma is not None and g=="semantic" and live(agent_row)[0]==SEG:
            m=semantic(x["semantic"],live(agent_row)[1])
            for name,mat in m.items():sm[name]+=mat
            ss+=1
        if set(masks)!=set(COMPETITORS[size]):
            missing.append(dict(id=k,domain=g,why="control missing"));continue
        methods=combined(g,size,masks)
        if ma is None or ma.shape!=y.shape:
            missing.append(dict(id=k,domain=g,why="no same-grid agent prediction"))
            methods["agent"]=1-y  # Only the documented worst-case bound, never the empirical score.
        else:methods["agent"]=ma
        check(all(np.isin(v,[0,1]).all() and v.shape==y.shape for v in methods.values()),"unexpected support loss")
        # Memoize only the per-sample confusion calculation for reused fixed masks.
        memo={}
        for v in methods.values():
            if id(v) not in memo:memo[id(v)]=counts_vec(v,y)
        a=np.stack([memo[id(methods[n])] for n in METHODS])
        row=dict(id=k,domain=g,parent=x["parent"],counts=a)
        lower.append(row)
        if ma is None or ma.shape!=y.shape:continue
        counts.append(row)
        raw.extend(dict(id=k,parent=x["parent"],domain=g,method=n,**as_matrix(line)) for n,line in zip(METHODS,a))
    check(len(counts)+len(missing)==len(q),"score denominator mismatch")
    check(len(lower)==len(q),"incomplete fixed outputs require explicit correction")
    if rules:
        csvout(out/"matched_rule_counts.csv",[dict(id=r["id"],parent=r["parent"],domain=r["domain"],method=m,**as_matrix(v))
                  for r in rules for m,v in zip(("agent","rules"),r["counts"])])
    details,summary,best=agg(counts)
    lower_table,lower_summary,lower_best=agg(lower)
    boot=paired(counts,best)
    by_method={r["method"]:r for r in summary}
    oracle=max(TABLE,key=lambda m:by_method[m]["macro_f1"])
    majority=max(VOTES,key=lambda m:by_method[m]["macro_f1"])
    for key,v in ftimes.items():timings.append(timed(key,v,"matched-independent-control"))
    for key,v in atime.items():timings.append(timed(key,v,"agent"))
    for key,v in rtime.items():timings.append(timed(key,v,"rules"))
    csvout(out/"totals.csv",summary);csvout(out/"by_source.csv",details)
    csvout(out/"counts.csv",raw);csvout(out/"timings.csv",timings)
    if missing:
        csvout(out/"worst_bound_counts.csv",[dict(id=r["id"],parent=r["parent"],domain=r["domain"],method=m,**as_matrix(v))
              for r in lower for m,v in zip(METHODS,r["counts"])])
    data=dict(agent=ar.evidence(),fixed=base.evidence(),verified_repeated_masks=checked,coverage=ainfo,rule_coverage=rinfo,
        summary=by_method,by_source=details,primary=best,gap=by_method["agent"]["macro_f1"]-by_method[best]["macro_f1"],manual=oracle,
        vote=majority,bootstrap=boot,n=len(counts),missing=missing,rule_missing=rulemiss,rule_support=paired_support_summary(rules),
        timing=timings,worst_case=dict(n=len(lower),agent=lower_summary[0],winner=lower_best,
             gap=lower_summary[0]["macro_f1"]-next(v["macro_f1"] for v in lower_summary if v["method"]==lower_best)),
        semantic=dict(n=ss,scores={name:semantic_metrics(mat,list(range(7))) for name,mat in sm.items()}),
        controls={n:list(v) for n,v in COMBOS.items()},source=sha(Path(__file__)),recount=sha(D/"monitor_audit.py"))
    save(out/"metrics.json",data)
    print("agent",data["summary"]["agent"]["macro_f1"],"strongest fixed",best,by_method[best]["macro_f1"],"advantage",data["gap"])
    print("reselected",boot["versus_reselected"],"given task",oracle,by_method[oracle]["macro_f1"],"worst case",data["worst_case"]["gap"])
    print("matched",len(counts),"missing",len(missing),"correct products",ainfo["correct_delivery"],"rule",rinfo["correct_delivery"])
    return data
if __name__=="__main__":evaluate(sys.argv[1],sys.argv[2])
