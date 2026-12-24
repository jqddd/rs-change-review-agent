"""Join the registered component or unified-order runs only after their named reports close."""
from paired_publish import P,proof,extra_prompts
from confirm_publish import proof as previous,check_context,C
from monitor_score import *
from collections import Counter,defaultdict
from pathlib import Path
import paired_math as mathpack
from datetime import datetime,timezone

EXPERIMENTS={
 "factors":dict(base="nextbase",guide="guideonly",memory="memoryonly",both="nextagent"),
 "joined":dict(original="joinedbase",rules="joinedrule",agent="nextmix")}
COMPARE={"factors":"fresh","joined":"development"}
def opened(mode,weights):
    record=(previous if mode.startswith("next") else proof)(mode)
    arc=Archive(record["batch"],weights).verify()
    check(arc.name==mode,"different workbench task")
    contexts=(check_context if mode.startswith("next") else extra_prompts)(arc)
    audit=load(arc.base/"report/audit.json")
    check(audit["evidence"]==arc.evidence(),"evidence mismatch")
    check(contexts==audit.get("context",audit.get("calls")),"changed planning events")
    record.pop("session",None)
    return record,arc,contexts
def prior_outputs(items):
    refs=defaultdict(dict)
    for x in items:
        if x["arm"] in ("original","rules"):refs[x["arm"]][x["id"]]=x
    return refs
def analyze(name):
    check(name in EXPERIMENTS,"unsupported follow-up")
    root=C/COMPARE[name]
    prior=load(root/"evidence.json")
    lock=load(P/"lock.json")
    pinned(P/"release.json",lock["release"])
    for file,digest in lock["files"].items():pinned(D/file,digest)
    check(prior["analysis"]==lock["parent"],"primary analysis drift")
    initial=prior_outputs(mathpack.cm.read(root,"requests.csv"))
    check(sha(root/"requests.csv")==prior["requests"],"changed prior decisions")
    runs=EXPERIMENTS[name]
    weights=approved_weights()
    opened_runs={mode:opened(mode,weights) for mode in runs.values()}
    arcs={role:opened_runs[mode][1] for role,mode in runs.items()}
    ref=next(iter(arcs.values()))
    truth=ref.answers();order=ref.order
    docs={};rows=[]
    baseline={};same=Counter();changed=[]
    for role,ar in arcs.items():
        check(ar.answers()==truth and ar.catalog==ref.catalog and ar.order==order,"different input or reference sequence")
        info,_,_=counters(ar,truth)
        docs[role]={r["id"]:r for r in info}
        if not ar.name.startswith("next"):
            check(ar.release==lock["release"] and ar.closed["seal"]==lock["jobs"][ar.name],"wrong control release")
        else:
            check(prior["executions"][ar.name]==ar.evidence(),"different original reference")
    if name=="factors":
        control=opened("nextcontrol",weights)[1]
        check(control.evidence()==prior["executions"]["nextcontrol"] and control.catalog==ref.catalog and control.answers()==truth,"fixed inference drift")
    else:
        for mode in ("mixed","control","sensors","sensorcheck"):
            baseline[mode]=Archive(prior["web"][mode]["batch"],weights).verify(verbose=False)
            check(baseline[mode].evidence()==prior["executions"][mode],"different first run")
    for i,k in enumerate(order,1):
        g=truth[k]
        if name=="factors":
            y=readmask(pinned(Path(g["target"]),g["target_sha256"]))
            controls=fixed_set(control.rows[k])
            check(set(controls)==set(COMPETITORS[g["size"]]),"incomplete controls")
        for role,arc in arcs.items():
            r=docs[role][k]
            record=arc.rows[k]
            mask=mask_for(record)
            check(r["binary_available"]==(mask is not None),"unexpected mask")
            logs=load(arc.base/"live"/k/"planner.json")
            prompt=arc.base/"live"/k/"prompt-evidence.json"
            types=[v["type"] for v in load(prompt)] if prompt.exists() else []
            check(("contract"in types)==(role in ("guide","both","agent")),"wrong component prompt")
            values={f:None for f in FIELDS}
            same_as_prior=None
            if name=="factors" and mask is not None:
                check(r["selected"] in controls and np.array_equal(mask,controls[r["selected"]]),"different independent prediction for "+k)
                values=as_matrix(counts_vec(mask,y));same[role]+=1
            if name=="joined" and role!="agent":
                old=initial[role][k]
                earlier=baseline[old["part"]]
                check(earlier.closed["receipts"][k]==old["receipt"] and earlier.catalog[k]==arc.catalog[k],"different earlier input")
                if mask is not None and r["selected"]==old["selected"]:
                    old_mask=mask_for(earlier.rows[k])
                    same_as_prior=np.array_equal(mask,old_mask)
                    if same_as_prior:same[role]+=1
                    else:changed.append([role,k])
            rows.append(dict(arm=role,part=runs[role],guide="contract" in types,memory="history" in types,
               planner_calls=len(logs),parent=g["parent"],side=g.get("size"),equal_to_split=same_as_prior,**r,**values))
        if i%100==0:print("checked",name,i,flush=True)
    csvout(P/(name+".csv"),rows)
    doc=mathpack.evaluate(P,name,root,5000)
    if name=="factors":
        for arm,s in doc["delivery"].items():check(s["binary_available"]["n"]==same[arm],"incomplete repeat comparison")
    else:
        for arm in ("rules","original"):
            check(sum(v["equal_to_split"] is False for v in rows if v["arm"]==arm)==sum(r==arm for r,_ in changed),"mask count")
    evid=dict(analysis=sha(P/"lock.json"),jobs=lock["jobs"],equal=dict(same),different=changed,source=sha(Path(__file__)),
        decisions=sha(P/(name+".csv")),reference=prior["requests"],web={k:x[0]for k,x in opened_runs.items()},
        executions={k:x[1].evidence()for k,x in opened_runs.items()},prompts={k:x[2] for k,x in opened_runs.items()})
    for filename,value in ((name+"-evidence.json",evid),(name+"-results.json",doc)):
        p=P/filename
        if p.exists():check(value==load(p),"previous results differ")
        else:save(p,value)
    print(name,doc["n"],"switches",doc["changes"],"target delivery",{k:v["correct_delivery"]["n"] for k,v in doc["delivery"].items()})
    if name=="factors":
        print("paired",doc["primary"].get("macro"))
        print("contrasts",doc["primary"].get("delta"))
        print("intervals",doc.get("bootstrap",{}).get("effects"))
    else:print("decision drift",{k:{f:len(u)for f,u in v.items() if u}for k,v in doc["previous_mismatches"].items()},dict(same),changed[:2])
    return doc
if __name__=="__main__":analyze(sys.argv[1])
