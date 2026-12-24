"""Arithmetic and cohort checks for the component runs and unified-order comparison."""
from collections import Counter,defaultdict
from statistics import fmean
from pathlib import Path
import confirm_math as cm
import hashlib,json,math
G=("base","guide","memory","both")
J=("original","rules","agent")
METHODS={"rs_bifa_sysu_detect_changes":0,"rs_changeformer_detect_mixed_changes":3,
         "rs_mci_detect_roads":6,"rs_forestchat_detect_forest_changes":9,
         "rs_bifa_dsifn_detect_changes":0,"rs_bifa_clcd_detect_changes":1,"rs_mambascd_detect_semantic_changes":2}
CONTRASTS={"both_vs_base":(1,0,0,-1),"memory_without_guide":(0,1,0,-1),"memory_given_guide":(1,0,-1,0),
           "guide_without_memory":(0,0,1,-1),"guide_given_memory":(1,-1,0,0),"interaction":(1,-1,-1,1)}
POSITION=("both","memory","guide","base")
need=cm.need
def flag(v,col):
    need(v[col] in ("True","False"),"wrong boolean")
    return v[col]=="True"
def paired_rows(rows,kind):
    tags=G if kind=="factors" else J
    table={tag:{} for tag in tags}
    for r in rows:
        k=r["id"];arm=r["arm"]
        need(arm in tags and k not in table[arm],"duplicate observation")
        need(r["task"]!="T01" and len(r["receipt"])==64,"wrong task or receipt")
        need(flag(r,"correct_task")==(r["task"]==r["detected"]),"intent flag")
        need(flag(r,"correct_delivery")==(flag(r,"correct_goal") and flag(r,"has_product")),"delivery flag")
        need(flag(r,"automatic")==(flag(r,"correct_delivery") and r["status"]=="completed"),"completion flag")
        need((arm in ("guide","both") or arm=="agent" and kind=="joined")==flag(r,"guide"),"contract visibility")
        if flag(r,"memory"):
            need(arm in ("memory","both","agent") and int(r["eligible"])==2,"unapproved reference exposure")
        table[arm][k]=r
    original=table[tags[0]]
    order=sorted(original,key=lambda k:hashlib.sha256(("monitoring-mixed-workbench-v1/"+k).encode()).hexdigest())
    for arm,items in table.items():
        need(order==list(items),"nonidentical order")
        for i,k in enumerate(order,1):
            r=items[k]
            need(int(r["order"])==i and all(r[m]==original[k][m] for m in
                ("question","task","domain","source","parent","side")),"unpaired requests")
    tasks=[original[k]["task"] for k in order]
    return table,sum(a!=b for a,b in zip(tasks,tasks[1:]))
def delivery(rows):
    stats={}
    for arm,group in rows.items():
        batch=list(group.values())
        result={}
        for field in ("correct_task","correct_delivery","automatic","binary_available"):
            goals=defaultdict(list);questions=defaultdict(list)
            for r in batch:
                ok=flag(r,field)
                goals[r["task"]].append(ok);questions[r["task"],r["question"]].append(ok)
            n=sum(map(sum,goals.values()))
            result[field]=dict(n=n,denom=len(batch),rate=n/len(batch),by_task=fmean(map(fmean,goals.values())),
                 by_question=fmean(map(fmean,questions.values())),questions=len(questions),
                 tasks={t:dict(n=sum(l),denom=len(l)) for t,l in goals.items()})
        result.update(prompts=sum(int(r["planner_calls"]) for r in batch),status=dict(Counter(r["status"]for r in batch)),
           history=sum(flag(r,"memory") for r in batch),guide=sum(flag(r,"guide") for r in batch),
           multi=sum(int(r["eligible"])>1 for r in batch),calls=sum(int(r["model_calls"]) for r in batch),
           choices=dict(Counter(r["selected"]or "none" for r in batch if int(r["eligible"])>1)))
        stats[arm]=result
    return stats
def compare(items,a,b,field="correct_delivery"):
    by=defaultdict(list);wins=Counter()
    for k,r in items[a].items():
        x,y=flag(r,field),flag(items[b][k],field)
        wins["both" if x and y else "gain" if x else "loss" if y else "neither"]+=1
        by[r["task"],r["question"]].append(int(x)-int(y))
    pos=sum(sum(l)>0 for l in by.values());neg=sum(sum(l)<0 for l in by.values())
    return dict(gain=wins["gain"],loss=wins["loss"],both=wins["both"],neither=wins["neither"],net=wins["gain"]-wins["loss"],
           win_questions=pos,loss_questions=neg,tied_questions=len(by)-pos-neg)
def contrasts(values):
    return {name:sum(a*values[role] for a,role in zip(weights,POSITION)) for name,weights in CONTRASTS.items()}
def effects_ci(grid,draws):
    import numpy as np
    rng=np.random.default_rng(20261224)
    groups=cm.domain_order(grid)
    need(list(groups)==list(cm.SPLITS),"not all seven sources")
    sizes=Counter(cm.SPLITS[d] for d in groups)
    scores=np.zeros((draws,4));units={}
    for d in groups:
        pos=defaultdict(lambda:np.zeros((4,3),np.int64))
        for v in grid.values():
            if d==v["domain"] and set(G)<=v["masks"].keys():
                pos[v["parent"]]+=np.asarray([v["masks"][k][:3]for k in POSITION])
        data=np.stack([pos[p] for p in sorted(pos)])
        count=len(pos);units[d]=count
        for start in range(0,draws,200):
            size=min(draws-start,200)
            sel=rng.integers(0,count,size=(size,count))
            t,p,n=np.moveaxis(data[sel].sum(axis=1),-1,0)
            with np.errstate(divide="ignore",invalid="ignore"):
                scores[start:start+size]+=np.where(t+n>0,2*t/(2*t+p+n),np.nan)/(len(sizes)*sizes[cm.SPLITS[d]])
    combined=contrasts(dict(zip(POSITION,scores.T)))
    return dict(draws=draws,seed=20261224,units=units,effects={k:cm.interval(v) for k,v in combined.items()})
def score(items,fixed,draws):
    grid=cm.parse(fixed)
    need(set(grid)==set(items["base"]),"different independent controls")
    same=Counter();unchanged=Counter();expect=Counter();cohort={}
    for k,q in grid.items():
        mat=q["masks"]
        records={}
        for tag in G:
            r=items[tag][k]
            need((q["domain"],q["parent"],q["side"])==(r["domain"],r["parent"],int(r["side"])),"different target grid")
            if flag(r,"binary_available"):
                need(r["selected"] in METHODS,"wrong tool")
                key=cm.BASE[METHODS[r["selected"]]]
                m=tuple(int(r[p])for p in ("tp","fp","fn","tn"))
                need(mat[key]==m and q["pos"]==m[0]+m[2],"tool prediction changed")
                records[tag]=m
            else:need(not any(r[p] for p in ("tp","fp","fn","tn")),"phantom matrix")
            if tag in ("base","both"):
                v="original" if tag=="base" else "agent"
                need(mat.get(v)==records.get(tag),"primary output changed")
        for a,b in (("memory","base"),("both","guide")):
            pair=a+"_"+b;r=items[a][k];s=items[b][k]
            if r["candidates"]==s["candidates"] and r["detected"]==s["detected"]:same[pair]+=1
            if r["selected"]==s["selected"]:unchanged[pair]+=1
            if b in records:
                estim=mat["fixed_01"] if "rs_bifa_sysu_detect_changes" in s["candidates"].split(" | ") and "rs_changeformer_detect_mixed_changes" in s["candidates"].split(" | ") else records[b]
                expect[pair+"_available"]+=1
                if estim==records.get(a):expect[pair+"_equal_counts"]+=1
        if "both" in records:
            expect["guide_counterfactual_available"]+=1
            if mat["contract_cf"]==records.get("guide"):expect["guide_equals_cf_counts"]+=1
        cohort[k]=dict(q,masks=records)
    def describe(bound):
        # cm.view only accepts the three registered variant names for missing outputs.
        data=cohort
        if bound:
            data={}
            for k,r in cohort.items():
                missing=(0,r["side"]**2-r["pos"],r["pos"],0)
                data[k]=dict(r,masks={name:r["masks"].get(name,missing)for name in G})
        view=cm.view(data,G)
        if "undefined" in view:return dict(n=view["n"],undefined=view["undefined"])
        f={tag:view["summary"][tag]["macro"]for tag in G}
        return dict(n=view["n"],macro=f,delta=contrasts(f),
                    by_task={t:v["by_goal"] for t,v in view["summary"].items()})
    rates=delivery(items)
    primary=describe(False)
    out=dict(primary=primary,bound=describe(True),matching=dict(same_candidates=dict(same),
          unchanged=dict(unchanged),counterfactual=dict(expect)),delivery=rates,
          net_delivery=contrasts({k:v["correct_delivery"]["n"] for k,v in rates.items()}))
    if draws and "undefined" not in primary:out["bootstrap"]=effects_ci(cohort,draws)
    out["matched"]={a+"_vs_"+b:compare(items,a,b) for a,b in
              (("both","base"),("memory","base"),("both","guide"),("guide","base"),("both","memory"))}
    return out
def joined(items,old):
    before=cm.read(old,"requests.csv")
    index={arm:{v["id"]:v for v in before if v["arm"]==arm}for arm in J}
    diff={}
    for arm,group in items.items():
        base=index[arm];need(base.keys()==group.keys(),"previous cases unavailable")
        for k,r in group.items():
            need(all(base[k][f]==r[f] for f in ("task","question","source","domain")),"paired comparison drift")
            if arm=="agent":need(r["receipt"]==base[k]["receipt"],"unexpected assisted run")
        diff[arm]={field:[k for k,r in group.items() if r[field]!=base[k][field]] for field in
             ("detected","candidates","correct_task","selected","status","correct_delivery","automatic","binary_available")}
    return dict(delivery=delivery(items),previous_mismatches=diff,matched={k:compare(items,"agent",k) for k in ("rules","original")})
def evaluate(path,kind,reference,draws=0):
    need(kind in ("factors","joined"),"wrong analysis name")
    cases=cm.read(path,kind+".csv")
    groups,changes=paired_rows(cases,kind)
    n=len(groups[next(iter(groups))])
    expected=(966,713,50) if kind=="factors" else (1087,882,41)
    need((n,changes,len(set(r["question"] for r in cases)))==expected,"sample or order changes")
    value=score(groups,reference,draws) if kind=="factors" else joined(groups,reference)
    return dict(n=n,changes=changes,**value)
