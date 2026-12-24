"""Join released follow-up workbench receipts. This process starts only after the arms close."""
from confirm_publish import proof,check_context,C
from monitor_score import *
from verify_mixed import check_workbench
import confirm_math as independent
from pathlib import Path
from collections import Counter,defaultdict
import csv,json,sys
from datetime import datetime,timezone
PANEL={"development":("nextmix",),"fresh":("nextagent","nextcontrol","nextbase")}
def bundle(name):
    closed={mode:proof(mode) for mode in PANEL[name]}
    if name=="development":
        closed.update(check_workbench(["control","mixed","sensors","sensorcheck"]))
    index=load(C/"locked.json")
    check(sha(C/"release.json")==index["release"],"unregistered revision")
    refs=approved_weights()
    runs={}
    for mode,receipt in closed.items():
        ar=Archive(receipt["batch"],refs).verify()
        if mode.startswith("next"):
            check(ar.name==mode and ar.release==index["release"],"unlocked follow-up batch")
            ctx=check_context(ar)
            v=load(ar.base/"report/audit.json")
            check(v["evidence"]==ar.evidence() and ctx==v["context"],"report no longer corresponds to run")
        runs[mode]=ar
    return closed,runs
def pair(name,runs):
    groups=({"original":["nextbase"],"agent":["nextagent"],"rules":["nextcontrol"]} if name=="fresh" else
        {"original":["mixed","sensors"],"agent":["nextmix"],"rules":["control","sensorcheck"]})
    r0=runs[groups["agent"][0]]
    order=r0.order
    actual=r0.catalog
    q=r0.answers()
    invocations=[];records={};decisions={}
    for role,modes in groups.items():
        rows={};meta={}
        for m in modes:
            arc=runs[m]
            check(arc.mode==("rules" if role=="rules" else "local"),"unexpected comparison role")
            check(arc.order==[k for k in order if k in arc.catalog],"paired ordering changed")
            check(arc.catalog=={k:actual[k] for k in arc.order},"different inputs or wording")
            truth=arc.answers()
            check(truth=={k:q[k] for k in arc.order},"different evaluation key")
            check(not set(arc.rows)&set(rows),"duplicated request")
            ds,_,_=counters(arc,truth)
            for i in ds:
                k=i["id"]
                log=load(arc.base/"live"/k/"planner.json")
                events=load(arc.base/"live"/k/"prompt-evidence.json") if role=="agent" else []
                prompts=",".join(e["type"] for e in events)
                md=dict(arm=role,part=m,prompts=prompts,planner_calls=len(log),**i)
                meta[k]=md
            rows.update(arc.rows)
        check(set(rows)==set(order) and set(meta)==set(order),"incomplete pairing")
        records[role]=rows;decisions[role]=meta
        for j,k in enumerate(order,1):
            invocations.append(dict(mixed_index=j,**meta[k]))
    return q,order,records,decisions,invocations
def count_rgb(src,k,meta,records,grids,prepared,cc):
    n=src["size"];domain=src["domain"];parent=src["parent"]
    y=readmask(pinned(Path(src["target"]),src["target_sha256"]))
    check(y.shape==(n,n) and np.isin(y,[0,1]).all(),"different reference support")
    controls=fixed_set(records["rules"][k])
    check(set(controls)==set(COMPETITORS[n]),"incomplete fixed set")
    check(all(v.shape==y.shape and np.isin(v,[0,1]).all() for v in controls.values()),"grid changed")
    methods=combined("forest" if domain=="forest480" else domain,n,controls)
    cc["independent_controls"]+=len(controls)
    for arm,group in records.items():
        row=group[k];tool,out=live(row)
        actual=mask_for(row)
        if actual is None:continue
        check(tool in controls and np.array_equal(controls[tool],actual),"detector changed with scheduling")
        cc["identical_"+arm]+=1
        methods[arm]=actual
        if arm=="agent":
            choices=set(meta[arm][k]["candidates"].split(" | "))
            duo=choices=={BIFA,CF}
            methods["contract_bifa"]=controls[BIFA] if duo else actual
            methods["contract_cf"]=controls[CF] if duo else actual
        if domain=="semantic" and tool==SEG:
            for desc,mat in semantic(src["semantic"],out).items():
                prepared[arm][desc]+=mat
    for tag,mask in methods.items():
        # Count foreground overlap directly, separately from the original scorer.
        tp=int(np.count_nonzero((mask==1)&(y==1)))
        fp=int(np.count_nonzero((mask==1)&(y==0)))
        fn=int(np.count_nonzero((mask==0)&(y==1)))
        tn=int(y.size)-tp-fp-fn
        check((tp,fp,fn,tn)==tuple(counts_vec(mask,y)),"count mismatch")
        grids.append(dict(id=k,domain=domain,parent=parent,method=tag,tp=tp,fp=fp,fn=fn,tn=tn))
def count_sensor(src,k,meta,records,rows,cc):
    truth=readmask(pinned(Path(src["target"]),src["target_sha256"]))
    original={}
    for arm,group in records.items():
        pred=mask_for(group[k]);tool=live(group[k])[0]
        exact=meta[arm][k]["correct_delivery"]
        scored=False;mat={tag:None for tag in FIELDS}
        if exact and pred is not None:
            check(pred.shape==truth.shape,"sensor shape")
            if tool in original:
                check(np.array_equal(original[tool],pred),"unrepeatable sensor map")
                cc["same_sensor"]+=1
            original[tool]=pred
            scored=bool(np.any((pred!=255)&(truth!=255)))
            if scored:mat=as_matrix(counts_vec(pred,truth))
        rows.append(dict(arm=arm,id=k,domain=src["domain"],scored=scored,**mat))
def digest_bound(name):
    doc=load(C/"analysis-lock.json")
    for loc,h in doc["files"].items():pinned(D/loc,h)
    check(doc["release"]==sha(C/"release.json"),"analysis lock drift")
    return sha(C/"analysis-lock.json")
def score_closed(name):
    lock=digest_bound(name)
    proofset,runs=bundle(name)
    truth,order,records,decisions,calls=pair(name,runs)
    dest=C/name;dest.mkdir(exist_ok=True)
    h=load(C/"history.json")
    if name=="fresh":
        check(not set(order)&set(h["ids"]),"same calibration images")
        check(len(order)==load(C/"sources.json")["n"],"wrong held-out observations")
    else:check(len(order)==1087 and set(h["ids"])<=set(order),"lost reference cases")
    csvout(dest/"requests.csv",calls)
    quality=[];sensor_rows=[];cc=Counter()
    sem=defaultdict(lambda:defaultdict(lambda:np.zeros((7,7),np.int64)))
    for j,k in enumerate(order,1):
        g=truth[k]
        if g["domain"] in independent.SPLITS:count_rgb(g,k,decisions,records,quality,sem,cc)
        else:
            check(name=="development","non-RGB in independent panel")
            count_sensor(g,k,decisions,records,sensor_rows,cc)
        if j%100==0:print("counted",j,flush=True)
    csvout(dest/"counts.csv",quality)
    if sensor_rows:csvout(dest/"sensor.csv",sensor_rows)
    checked=independent.summarize(dest,5000)
    check(checked["contacts"]==len(order) and checked["primary"]["n"]==cc["identical_agent"],"unmatched support")
    for arm in ("agent","original","rules"):
        check(checked["rgb"][arm]["overall"]["binary_available"]["n"]==cc["identical_"+arm],"repeat count")
    if name in PANEL:
        check(cc["independent_controls"]==runs["nextcontrol" if name=="fresh" else "control"].totals["fixed_verified"],"wrong number fixed")
    if name=="development":
        prior=load(D/"metrics/monitoring"/proofset["mixed"]["batch"]/"metrics.json")
        before=checked["original"]
        check(prior["n"]==before["n"] and abs(before["checks"][0]["gap"]-prior["gap"])<1e-12,"first analysis not reproducible")
    combined=dict(shuffle_switches=sum(truth[a]["task"]!=truth[b]["task"] for a,b in zip(order,order[1:])),
         web=proofset,executions={m:ar.evidence() for m,ar in runs.items()},equality=dict(cc),analysis=lock,
         semantic={m:{k:semantic_metrics(v,list(range(7))) for k,v in s.items()} for m,s in sem.items()},
         history=h["f1"],overlap=len(set(h["ids"])&set(order)),counts=sha(dest/"counts.csv"),requests=sha(dest/"requests.csv"))
    save(dest/"evidence.json",combined)
    save(dest/"results.json",checked)
    csvout(dest/"sensitivity.csv",checked["primary"]["checks"])
    print(name,checked["primary"]["checks"][0],checked["primary"]["bootstrap"]["best"])
    print("paired original",checked["matched"].get("versus"),"lower",checked["lower"]["checks"][0])
    print("coverage",{k:r["overall"]["correct_delivery"]["n"] for k,r in checked["delivery"].items()})
    return checked
if __name__=="__main__":score_closed(sys.argv[1])
