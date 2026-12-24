"""Compare the two independent workbench histories without changing their decisions."""
from monitor_score import *
from report import summarize,GROUP,STATE
from recovery_policy import retry
from mcp_services.cross_scene.router import rule
from verify_mixed import check_workbench
import recount
import itertools
def approved_replay():
    for s in (D/"protocol/recovery.sha256").read_text().splitlines():
        h,f=s.split()
        pinned(D/f,h)
def trigger(first,entry):
    return retry(entry["question"],entry["inputs"],first["intent"],first["status"],first["reason"],
              bool(first.get("deliveries",first.get("verified_deliveries"))),
              any(c["tool"] not in STAGES for c in first["calls"]),rule(entry["question"]))
def match_rule(row,q):
    if not row.get("intent"):return False
    expected=rule(q)
    return all(expected[k]==row["intent"].get(k) for k in ("task","operation","requirement"))
def group_summary(items):
    fields=("exact_intent","correct_delivery","success","verified")
    out={}
    for g in GROUP:
        subset=[r for r in items if r["group"]==g]
        out[g]=dict(n=len(subset),**{k:sum(r[k] for r in subset) for k in fields},
          task=sum(r["task"]==r["detected"] for r in subset),
          statuses=dict(Counter(r["status"] for r in subset)),
          incorrect_returns=sum(r["verified"] and not r["correct_delivery"] for r in subset),
          stopped_as_expected=sum(not r["verified"] and r["expected_status"] for r in subset))
    return out

def missions():
    approved_replay()
    proof=check_workbench(["check","all"])
    raw={};facts={};orders=[]
    for mode in ("all","check"):
        root=D/"runs"/proof[mode]["batch"]
        tr=load(root/"transport.json")
        orders.append([r["key"] for r in tr["receipts"]])
        f,items=summarize(root,False,write=False)
        check(items==load(root/"report/evidence.json"),"published details drift")
        raw[mode]={r["key"]:r for r in items}
        facts[mode]=dict(facts=f,groups=group_summary(items))
    check(orders[0]==orders[1] and len(set(orders[0]))==43,"not the same 43 cases")
    entries=load(D/"protocol/missions/requests.json")
    tmp=[];export=[]
    for i,k in enumerate(orders[0],1):
        a=raw["all"][k];b=raw["check"][k]
        x=load(a["raw_report"]);y=load(b["raw_report"])
        entry=entries[k]
        check(a["question"]==b["question"]==entry["question"] and a["task"]==b["task"],"question drift")
        repair=trigger(x,entry)
        if repair:check(match_rule(y,a["question"]),"archived backup route does not match")
        choice=b if repair else a
        tmp.append(choice)
        export.append(dict(order=i,key=k,group=a["group"],task=a["task"],name=a["name"],question=a["question"],source=a["source"],
            agent_goal=a["detected"],rules_goal=b["detected"],agent_delivery=a["correct_delivery"],rules_delivery=b["correct_delivery"],
            agent_status=a["status"],rules_status=b["status"],agent_reason=a["reason"],rules_reason=b["reason"],
            agent_actual=a["verified"],rules_actual=b["verified"],agent_auto=a["success"],rules_auto=b["success"],
            selected=" | ".join(a["tools"]),keyword_selected=" | ".join(b["tools"]),replay_action=repair or "",replay_delivery=choice["correct_delivery"],
            agent_sha256=a["sha256"],rules_sha256=b["sha256"]))
    facts["replay"]=dict(groups=group_summary(tmp),triggered=[r["key"] for r in export if r["replay_action"]])
    folder=D/"metrics/intent";folder.mkdir(parents=True,exist_ok=True)
    save(folder/"metrics.json",dict(facts=facts,workbench=proof));csvout(folder/"cases.csv",export)
    for k,m in facts.items():
        print(k,[(s,d["correct_delivery"],d["n"],d['incorrect_returns']) for s,d in m["groups"].items()])
    print("replay",facts["replay"]["triggered"])
    return facts,export

def scale_sensitivity(primary,batch="2ce1f243aa10d5ff"):
    a=Archive(batch).verify()
    check(a.name=="scaleeffect" and len(a.order)==83,"scaled forest trial mismatch")
    q=a.answers()
    native=load(D/"protocol/mixedlocal.answers.json")
    check(set(r["parent"] for r in native.values() if r["domain"]=="forest")==set(str(r["parent"]).split("#")[0] for r in q.values()),"forest parent mismatch")
    stats=defaultdict(list)
    for k in a.order:
        r=q[k];truth=readmask(pinned(Path(r["target"]),r["target_sha256"]))
        masks=fixed_set(a.rows[k])
        check(len(masks)==4,"missing scaled arm")
        for tool,p in masks.items():stats[tool].append(counts_vec(p,truth))
    z={}
    for tool,terms in stats.items():
        j=next(n for n,v in COMBOS.items() if v[0]==tool)
        raw=next(r for r in primary["by_source"] if r["method"]==j and r["domain"]=="forest")
        z[NAMES[tool]]=dict(native_n=raw["n"],native=raw["f1"],scaled_n=len(terms),scaled=metric(np.stack(terms).sum(0))["f1"])
    return dict(batch=batch,results=z)

def report_replay(arc,base,q,data,folder):
    approved_replay()
    check(arc.order==base.order,"unpaired")
    actions=[];byq=defaultdict(list)
    # Lock decisions without consulting any ground-truth fields or backup model quality.
    task_picks={}
    for k in arc.order:
        x=arc.rows[k]["live"];e=arc.catalog[k]
        task_picks[k]=trigger(x,e)
    save(folder/"retry-decisions.json",task_picks)
    counts=[];bound=[];fail=[];extra=0;times=0.;results=[]
    for k in arc.order:
        reason=task_picks[k];first=arc.rows[k]["live"];second=base.rows[k]["live"]
        e=arc.catalog[k]
        if reason:
            check(match_rule(second,e["question"]),"second route mismatch")
            extra+=len(second["calls"]);times+=sum(c["seconds"] for c in second["calls"])
        chosen=base.rows[k] if reason else arc.rows[k]
        current=chosen["live"]
        tool,out=live(chosen);intent=current["intent"] or {}
        g=q[k]
        same=intent.get("task")==g["task"] and intent.get("operation")=="detect" and intent.get("requirement")=="standard"
        item=dict(id=k,task=g["task"],question=e["question"],action=reason or "",first=first["status"],status=current["status"],
          tool=tool or "",target_delivery=bool(same and tool),wrong_delivery=bool(tool and not same),
          automatic=bool(tool and same and current["status"]=="completed"),binary="mask_label" in out)
        results.append(item)
        if reason:actions.append(item)
        y=readmask(pinned(Path(g["target"]),g["target_sha256"]))
        p=mask_for(chosen);ok=p is not None and p.shape==y.shape
        if not ok:fail.append(k)
        ctrls=combined(g["domain"],g["size"],fixed_set(base.rows[k]))
        ctrls["agent"]=p if ok else 1-y
        check(all(z.shape==y.shape and np.isin(z,[0,1]).all() for z in ctrls.values()),"grid mismatch")
        stack=np.stack([counts_vec(ctrls[m],y) for m in METHODS])
        row=dict(id=k,domain=g["domain"],parent=g["parent"],counts=stack)
        if ok:counts.append(row)
        bound.append(row)
    csvout(folder/"replay-decisions.csv",results)
    csvout(folder/"replay-counts.csv",[dict(id=r["id"],parent=r["parent"],domain=r["domain"],method=m,**as_matrix(z))
            for r in counts for m,z in zip(METHODS,r["counts"])])
    _,scores,winner=agg(counts);_,lower,low=agg(bound)
    verify=recount.charts(recount.readcounts(folder/"replay-counts.csv"))
    check(all(abs(v["macro_f1"]-verify[v["method"]]["macro"])<1e-12 for v in scores),"replay recount mismatch")
    return dict(triggers=len(actions),ids=[r["id"] for r in actions],recovered=sum(r["target_delivery"] for r in actions),
        wrong_retry=sum(r["wrong_delivery"] for r in actions),new_rpc=extra,extra_tool_seconds=times,
        delivered=sum(r["target_delivery"] for r in results),automatic=sum(r["automatic"] for r in results),
        wrong=sum(r["wrong_delivery"] for r in results),size=len(counts),missing=fail,agent=scores[0],winner=winner,
        scores={v["method"]:v for v in scores},bootstrap=paired(counts,winner),bound=lower[0],bound_winner=low,
        gap=scores[0]["macro_f1"]-next(v["macro_f1"] for v in scores if v["method"]==winner),
        bound_gap=lower[0]["macro_f1"]-next(v["macro_f1"] for v in lower if v["method"]==low))
def question_table(folder):
    r=recount.read(folder/"rules.csv")
    a=recount.read(folder/"decisions.csv")
    check([x["id"] for x in a]==[x["id"] for x in r],"rule support mismatch")
    def yes(rec,key):return rec[key]=="True"
    by_q=defaultdict(list)
    for u,v in zip(a,r):
        check(u["question"]==v["question"],"different questions")
        by_q[(u["task"],u["question"])].append((u,v))
    rows=[]
    for (task,q),pairs in sorted(by_q.items()):
        row=dict(task=task,question=q,n=len(pairs))
        for j,method in enumerate(("agent","rules")):
            for col in ("correct_task","correct_delivery","automatic","binary_available","has_product"):
                row[method+"_"+col]=sum(yes(x[j],col) for x in pairs)
            row[method+"_detected"]=" | ".join(sorted({x[j]["detected"] for x in pairs}))
        rows.append(row)
    check(len(rows)==30 and sum(r["n"] for r in rows)==593,"question count mismatch")
    csvout(folder/"questions.csv",rows)
    result={}
    for m in ("agent","rules"):
        result[m]=dict(n_questions=len(rows),equal_question_task=float(np.mean([r[m+"_correct_task"]/r["n"] for r in rows])),
          equal_question_delivery=float(np.mean([r[m+"_correct_delivery"]/r["n"] for r in rows])),
          always_delivered=sum(r[m+"_correct_delivery"]==r["n"] for r in rows),
          at_least_once=sum(r[m+"_correct_delivery"]>0 for r in rows),
          wrong=sum(r[m+"_has_product"]-r[m+"_correct_delivery"] for r in rows))
    return result
def main(batch):
    f=D/"metrics/monitoring"/batch
    data=load(f/"metrics.json")
    check(data["agent"]["batch"]==batch,"batch mismatch")
    a=Archive(batch).verify();b=Archive(data["fixed"]["batch"],a.approved).verify()
    out=recount.audit(f,5000)
    for key,doc in out["bootstrap"].items():
        for stat,v in doc.items():check(abs(data["bootstrap"][key][stat]-v)<1e-12,"independent CI mismatch")
    check(abs(out["checks"][0]["gap"]-data["gap"])<1e-12,"recount failed")
    if data["missing"]:check(abs(out["bound"]["gap"]-data["worst_case"]["gap"])<1e-12,"bound mismatch")
    q=question_table(f)
    rep=report_replay(a,b,a.answers(),data,f)
    save(f/"independent.json",out)
    save(f/"review.json",dict(question=q,replay=rep,policy=sha(D/"recovery_policy.py"),source=sha(Path(__file__))))
    print(batch,len(a.order),len(b.order),"recomputed with independent formula")
    print('retry',rep["triggers"],rep["recovered"],rep["wrong_retry"],'gap',rep["gap"],flush=True)
    print('question',q,flush=True)
    save(f/"scale.json",scale_sensitivity(data))
if __name__=="__main__":
    if len(sys.argv)>1:main(sys.argv[1])
    else:missions()
