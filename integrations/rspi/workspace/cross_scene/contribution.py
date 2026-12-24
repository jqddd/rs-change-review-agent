"""Paired descriptive diagnostics for existing workbench outputs. No retuning or model calls."""
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median
import hashlib,json,math,sys
import confirm_math as cm

D=Path(__file__).resolve().parent
BIFA="rs_bifa_sysu_detect_changes"
CF="rs_changeformer_detect_mixed_changes"
CANDIDATES={BIFA,CF}
require=cm.need
def filehash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def readjson(path):
    return json.loads(path.read_text(encoding="utf8"))
def past(folder,history):
    doc=readjson(history)
    require(doc["counts_sha256"]==filehash(folder/"counts.csv") and doc["decisions"]==filehash(folder/"decisions.csv"),"historical evidence")
    bank=defaultdict(dict)
    ids=[r["id"] for r in cm.read(folder,"decisions.csv") if r["domain"]=="land256"][:12]
    require(ids==doc["ids"] and len(set(ids))==doc["n"]==12,"historical order")
    for row in cm.read(folder,"counts.csv"):
        if row["id"] in ids and row["method"] in ("fixed_01","fixed_04"):
            bank[row["id"]][row["method"]]=tuple(int(row[q]) for q in ("tp","fp","fn","tn"))
    def one(omit):
        matrices={tool:cm.plus(bank[k][tag] for k in ids if k!=omit) for tool,tag in ((BIFA,"fixed_01"),(CF,"fixed_04"))}
        scores={k:cm.f1(m) for k,m in matrices.items()}
        require(all(s is not None for s in scores.values()),"undefined scores on history")
        if omit is None:
            require({k:list(v) for k,v in matrices.items()}==doc["counts"],"historical counts")
            require({k:round(v,6) for k,v in scores.items()}==doc["f1"] and scores[BIFA]>scores[CF],"wrong recommendation")
        return dict(omit=omit,f1=scores,gap=scores[BIFA]-scores[CF])
    full=one(None)
    loo=[one(k) for k in ids]
    return dict(reference=full,leave_one=loo,positive=sum(z["gap"]>0 for z in loo),
                smallest=min(z["gap"] for z in loo),largest=max(z["gap"] for z in loo))
def truth(row,key):
    s=row[key];require(s in ("True","False"),"bad flag "+key)
    return s=="True"
def profile(rows):
    eligible=Counter(int(r["eligible"]) for r in rows)
    calls=Counter(r["prompts"] for r in rows)
    products=sum(truth(r,"has_product") for r in rows)
    ok=sum(truth(r,"correct_delivery") for r in rows)
    auto=sum(truth(r,"automatic") for r in rows)
    check=Counter(r["status"] for r in rows if truth(r,"correct_delivery"))
    times=[[float(r[x]) for x in ("plan_seconds","rpc_seconds")] for r in rows]
    require(all(min(t)>=0 and math.isfinite(sum(t)) for t in times),"invalid call duration")
    pair=[r for r in rows if set(r["candidates"].split(" | "))==CANDIDATES]
    return dict(n=len(rows),goal=ok,manual=ok-auto,review=check["needs_review"],auto=auto,missing=len(rows)-products,
        off_goal=products-ok,planning=sum(int(r["planner_calls"])for r in rows),model=sum(int(r["model_calls"]) for r in rows),
        history=sum("history" in r["prompts"].split(",") for r in rows),options={str(k):v for k,v in eligible.items()},
        double=len(pair),chosen=dict(Counter(r["selected"] or "none" for r in pair)),prompts=dict(calls),
        plan=sum(t[0] for t in times),rpc=sum(t[1] for t in times),median_plan=median(t[0] for t in times),
        median_rpc=median(t[1] for t in times),median_sum=median(sum(t) for t in times))
def compare(rows,arm,flag):
    values=Counter();questions=defaultdict(list);task=defaultdict(Counter)
    # Aggregate repeated phrasings before comparing their success rates.
    for k,r in rows["agent"].items():
        p,q=truth(r,flag),truth(rows[arm][k],flag)
        tag="both" if p and q else "gain" if p else "loss" if q else "neither"
        values[tag]+=1
        task[r["task"]][tag]+=1
        questions[r["task"],r["question"]].append(int(p)-int(q))
    outcomes=Counter()
    for key,seq in questions.items():
        label="win" if sum(seq)>0 else "loss" if sum(seq)<0 else "tie"
        outcomes[label]+=1
    def complete(dic):return {t:dic[t] for t in ("gain","loss","both","neither")}
    return dict(**complete(values),different=values["gain"]-values["loss"],phrases={x:outcomes[x]for x in ("win","tie","loss")},
                tasks={k:complete(v) for k,v in task.items()})
def decomposition(grid,meta,matched):
    # Same support, identical policy on original vs revised candidate sets.
    entries=[];duo=Counter()
    for k,r in grid.items():
        masks=r["masks"]
        if "original" not in masks or "agent" not in masks:continue
        z=dict(masks)
        for tag,out in (("original","prior_bifa"),("agent","updated_bifa")):
            chosen=set(meta[tag][k]["candidates"].split(" | "))
            if chosen==CANDIDATES:
                require(r["side"]==256,"not compatible with historical reference")
                z[out]=masks["fixed_01"];duo[tag]+=1
            else:z[out]=masks[tag]
        require(z["updated_bifa"]==masks["contract_bifa"],"different replacement mapping")
        entries.append(dict(r,masks=z))
    require(len(entries)==matched["n"],"wrong paired support")
    if "undefined" in matched:return dict(n=len(entries),undefined=matched["undefined"])
    keys=("original","prior_bifa","updated_bifa","agent")
    scores=[cm.describe(entries,cm.domain_order(grid),k)["macro"] for k in keys]
    diff=[b-a for a,b in zip(scores,scores[1:])]
    require(math.isclose(sum(diff),matched["versus"]["original"],abs_tol=1e-12),"decomposition does not add up")
    return dict(n=len(entries),dual=dict(duo),f1=dict(zip(keys,scores)),deltas=dict(zip(("historical_preference","updated_routing","actual_choice"),diff)),net=sum(diff))
def sensors(folder,meta):
    rows=cm.read(folder,"sensor.csv")
    require(len(rows)==3*494,"incomplete extended scores")
    data=defaultdict(list)
    for row in rows:
        key=row["id"];arm=row["arm"];r=meta[arm][key]
        require(row["domain"]==r["domain"] and r["domain"] not in cm.SPLITS,"wrong extended request")
        data[arm,row["domain"]].append(row)
    out={}
    for (arm,domain),rr in data.items():
        good=[z for z in rr if truth(z,"scored")]
        require(len(set(r["id"] for r in rr))==len(rr) and all(truth(meta[arm][z["id"]],"correct_delivery") for z in good),"extended pairing")
        mat=tuple(sum(int(v[m]) for v in good) for m in ("tp","fp","fn","tn"))
        out.setdefault(arm,{})[domain]=dict(n=len(rr),scored=len(good),pixels=sum(mat),**cm.score_sum(mat))
    require(len(data)==12 and all(len(v)==4 for v in out.values()),"wrong number of extra sources")
    return out
def calculate(folder,phase):
    doc=readjson(folder/"results.json");proof=readjson(folder/"evidence.json")
    require(filehash(folder/"requests.csv")==proof["requests"] and filehash(folder/"counts.csv")==proof["counts"],"input digest")
    records=cm.read(folder,"requests.csv")
    meta={arm:{r["id"]:r for r in records if r["arm"]==arm} for arm in cm.VARIANTS}
    keys=list(meta["agent"])
    order=sorted(keys,key=lambda k:hashlib.sha256(("monitoring-mixed-workbench-v1/"+k).encode()).hexdigest())
    require(len(keys)==doc["contacts"] and keys==order and len(records)==3*len(order),"wrong shuffle")
    require(all(len(r["receipt"])==64 and all(c in "0123456789abcdef" for c in r["receipt"]) for r in records),"invalid receipt digest")
    for arm,group in meta.items():
        require(list(group)==order and [int(v["mixed_index"]) for v in group.values()]==list(range(1,len(order)+1)),"pairing order")
        for k,r in group.items():
            require(all(r[f]==meta["agent"][k][f] for f in ("question","task","domain","source")),"unpaired request")
            require(truth(r,"correct_task")==(r["detected"]==r["task"]),"incorrect goal flag")
            require(truth(r,"correct_delivery")==(truth(r,"correct_goal") and truth(r,"has_product")),"delivery flag")
            require(truth(r,"automatic")==(truth(r,"correct_delivery") and r["status"]=="completed"),"automatic flag")
            require((r["candidates"].count(" | ")+1 if r["candidates"] else 0)==int(r["eligible"]),"candidate mismatch")
            require(bool(r["selected"])==truth(r,"has_product"),"delivery without selection")
            require(not r["selected"] or r["selected"] in r["candidates"].split(" | "),"ineligible tool")
    tasks=[r["task"] for r in meta["agent"].values()]
    require("T01" not in tasks and sum(a!=b for a,b in zip(tasks,tasks[1:]))==proof["shuffle_switches"],"changed shuffle")
    profiles={arm:profile(list(rr.values())) for arm,rr in meta.items()}
    require(sum("contract" in r["prompts"].split(",") for r in meta["agent"].values())==len(keys),"missing goal prompts")
    require(all(v["history"]==0 for k,v in profiles.items() if k!="agent"),"control had access to history")
    pairs={other:{f:compare(meta,other,f) for f in ("correct_delivery","automatic")} for other in ("original","rules")}
    decomposition_result=decomposition(cm.parse(folder),meta,doc["matched"])
    return dict(profiles=profiles,paired=pairs,components=decomposition_result,
                sensors=sensors(folder,meta) if phase=="development" else {})
def prepare(phase):
    require(phase in ("fresh","development"),"bad phase")
    folder=D/"confirmation"/phase
    past_data=past(D/"metrics/monitoring/a16768da247d3fb1",D/"confirmation/history.json")
    measures=dict(history=past_data,**calculate(folder,phase))
    p=folder/"contribution.json"
    if p.exists():require(readjson(p)==measures,"different contribution data")
    else:p.write_text(json.dumps(measures,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)+"\n",encoding="utf8")
    print(phase,measures["components"])
    for arm,b in measures["paired"].items():
        print(arm,{k:v for k,v in b["correct_delivery"].items() if k!="tasks"})
if __name__=="__main__":
    for phase in sys.argv[1:] or ("fresh","development"):prepare(phase)
