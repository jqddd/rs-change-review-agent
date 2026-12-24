"""Pair registered DeepSeek and Qwen calls with the same verified native fixed results."""
from confirm_eval import count_rgb,count_sensor
from monitor_score import *
from confirm_publish import check_context, proof as localproof
from ds_readback import proof, verify, B
from verify_mixed import check_workbench
import confirm_math as cm
from verify_followup import directory
from collections import Counter,defaultdict
from pathlib import Path
import sys
MATCH={"dsfresh":"nextagent","dsmix":"nextmix","dsbase":"nextbase"}
def archives(name):
    check(name in MATCH,"invalid batch")
    receipt=proof(name)
    ds,api=verify(receipt["batch"])
    check(ds.evidence()==load(ds.base/"report/evidence.json") and load(ds.base/"report/audit.json")==api,"wrong model receipt")
    peer=MATCH[name]
    meta={name:receipt,peer:localproof(peer)}
    if name=="dsmix":meta.update(check_workbench(["control","sensorcheck"]))
    else:meta["nextcontrol"]=localproof("nextcontrol")
    groups={"agent":[ds],"original":[],"rules":[]}
    refs=approved_weights()
    for tag,ref in meta.items():
        if tag==name:continue
        arc=Archive(ref["batch"],refs).verify()
        if tag.startswith("next"):
            check(arc.name==tag and arc.release==sha(D/"confirmation/release.json"),"different release")
            check(arc.evidence()==load(arc.base/"report/evidence.json") and check_context(arc)==load(arc.base/"report/audit.json")["context"],"bad partner evidence")
        groups["original" if tag==peer else "rules"].append(arc)
    local=groups["original"][0]
    check(ds.catalog==local.catalog and ds.order==local.order and ds.cfg["history"]==local.cfg["history"],"different language inputs")
    return groups,meta,api
def score(name):
    groups,web,api=archives(name)
    ds=groups["agent"][0];order=ds.order
    targets=ds.answers()
    rows={};decisions={};flat=[]
    for role,arcs in groups.items():
        rows[role]={};decisions[role]={}
        for ar in arcs:
            check(ar.order==[k for k in order if k in ar.catalog] and not set(ar.order)&set(rows[role]),"order changed")
            check(ar.catalog=={k:ds.catalog[k] for k in ar.order} and ar.answers()=={k:targets[k] for k in ar.order},"source mismatch")
            rows[role].update(ar.rows)
            for record in counters(ar,ar.answers())[0]:
                k=record["id"];folder=ar.base/"live"/k
                prompts=load(folder/"planner.json")
                if (folder/"prompt-evidence.json").exists():
                    kinds=",".join(e["type"] for e in load(folder/"prompt-evidence.json"))
                else:kinds=""
                decisions[role][k]=dict(arm=role,part=ar.name,prompts=kinds,planner_calls=len(prompts),**record)
        check(set(order)==set(rows[role])==set(decisions[role]),"unpaired requests")
        flat.extend(dict(mixed_index=i,**decisions[role][k])for i,k in enumerate(order,1))
    out=B/name
    out.mkdir(exist_ok=True)
    check(not (out/"results.json").exists(),"immutable scored set already exists")
    guesses=[];sensor=[];cc=Counter()
    sem=defaultdict(lambda:defaultdict(lambda:np.zeros((7,7),np.int64)))
    for j,k in enumerate(order,1):
        v=targets[k]
        if v["domain"] in cm.SPLITS:count_rgb(v,k,decisions,rows,guesses,sem,cc)
        else:
            check(name=="dsmix","unexpected sensor")
            count_sensor(v,k,decisions,rows,sensor,cc)
        if j%100==0:print("compared",j,flush=True)
    csvout(out/"requests.csv",flat)
    csvout(out/"counts.csv",guesses)
    if sensor:csvout(out/"sensor.csv",sensor)
    checked=cm.summarize(out,5000)
    check(checked["contacts"]==len(order) and checked["primary"]["n"]==cc["identical_agent"],"mask support")
    for arm in groups:
        check(checked["rgb"][arm]["overall"]["binary_available"]["n"]==cc["identical_"+arm],"mask equality")
    cc["goal_prompt_pairs"]=len(order)
    for k in order:
        local=groups["original"][0]
        left=load(ds.base/"live"/k/"planner.json")
        right=load(local.base/"live"/k/"planner.json")
        check(left[0]["prompt_sha256"]==right[0]["prompt_sha256"] and left[0]["data"]==right[0]["data"],"different goal prompts")
        for part in ("correct_delivery","automatic","correct_task"):
            votes=tuple(int(decisions[x][k][part])for x in ("agent","original"))
            cc[part+"_"+str(votes[0])+str(votes[1])]+=1
        if len(left)>1 and len(right)>1:
            cc["both_multi"]+=1
            if left[1]["data"]==right[1]["data"]:cc["same_model_inputs"]+=1
    overlap=len(set(order)&set(load(D/"confirmation/history.json")["ids"]))
    report=dict(name=name,peer=MATCH[name],web=web,api=api,overlap=overlap,equality=dict(cc),
        shuffle_switches=sum(targets[a]["task"]!=targets[b]["task"] for a,b in zip(order,order[1:])),
        executions={ar.name:ar.evidence() for sub in groups.values() for ar in sub},
        analysis=sha(B/"lock.json"),counts=sha(out/"counts.csv"),requests=sha(out/"requests.csv"),
        semantic={m:{k:semantic_metrics(v,list(range(7))) for k,v in s.items()} for m,s in sem.items()})
    save(out/"evidence.json",report)
    save(out/"results.json",checked)
    report=directory(out,"development" if name=="dsmix" else "fresh",5000)
    print(name,"matched",report["matched"]["n"],report["matched"]["versus"]["original"],report["matched"]["bootstrap"]["paired"]["original"])
    print("Delivery",{k:v["overall"]["correct_delivery"]["n"] for k,v in report["delivery"].items()})
if __name__=="__main__":score(sys.argv[1])
