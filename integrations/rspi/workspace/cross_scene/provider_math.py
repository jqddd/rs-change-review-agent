"""Read-only checks for reused reference outputs, the early prefix, providers and same-order delivery."""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import fmean
import json,sys,hashlib
import confirm_math as cm
import fixed_math as fm
import paired_math as pm
import contribution as ct
from confirm_math import need
D=Path(__file__).resolve().parent
DSNAME=("dsfresh","dsmix","dsbase")
ROOTS={"dsfresh":"fresh","dsbase":"fresh","dsmix":"development"}
TOOLS=pm.METHODS
KINDS=("correct_delivery","automatic","correct_task","has_product","binary_available")
FIELDS=("task","id","domain","source","question")
def read(path):return json.loads(path.read_bytes())
def requests(folder):
    rows=cm.read(folder,"requests.csv")
    bank={arm:{r["id"]:r for r in rows if r["arm"]==arm}for arm in cm.VARIANTS}
    order=list(bank["agent"])
    need(len(rows)==len(order)*3 and all(list(items)==order for items in bank.values()),"different paired order")
    need(order==sorted(order,key=lambda k:hashlib.sha256(("monitoring-mixed-workbench-v1/"+k).encode()).digest()),"not mixed")
    for k in order:
        a=bank["agent"][k]
        for rr in bank.values():
            r=rr[k]
            need(all(a[field]==r[field] for field in FIELDS),"changed input")
            need(ct.truth(r,"correct_task")==(r["detected"]==r["task"]),"changed intent")
            need(ct.truth(r,"correct_delivery")==(ct.truth(r,"has_product") and ct.truth(r,"correct_goal")),"changed delivery")
            need(ct.truth(r,"automatic")==(ct.truth(r,"correct_delivery") and r["status"]=="completed"),"not automatic")
            need(ct.truth(r,"has_product")==bool(r["selected"]),"missing selected tool")
            need(not r["selected"] or r["selected"] in r["candidates"].split(" | "),"invalid choice")
    return bank
def measurements(rr):
    def values(records):
        result={k:sum(ct.truth(r,k) for r in records) for k in KINDS}
        n=len(records)
        totals=Counter()
        for r in records:
            totals["plans"]+=int(r["planner_calls"])
            totals["models"]+=int(r["model_calls"])
            totals["mcps"]+=int(r["mcps"])
        return dict(n=n,**result,review=result["correct_delivery"]-result["automatic"],
            missing=n-result["has_product"],off=result["has_product"]-result["correct_delivery"],**totals)
    per=values(list(rr.values()));goals=defaultdict(list);phrases=defaultdict(list)
    for r in rr.values():
        goals[r["task"]].append(r);phrases[r["task"],r["question"]].append(r)
    def balanced(src):
        return fmean(fmean(ct.truth(r,"correct_delivery")for r in group)for group in src.values())
    return dict(**per,by_task=balanced(goals),by_question=balanced(phrases),phrases=len(phrases),
       goals={k:values(z) for k,z in goals.items()},rgb=values([x for x in rr.values() if x["domain"] in cm.SPLITS]),
       other=values([x for x in rr.values() if x["domain"] not in cm.SPLITS]))
def pair_counts(grid,method,peer):
    simple=Counter();examples={"win":[],"loss":[]}
    for k,row in grid.items():
        masks=row["masks"]
        if method not in masks or peer not in masks:continue
        a,b=masks[method],masks[peer]
        need(sum(a)==sum(b)==row["side"]**2 and a[0]+a[2]==row["pos"]==b[0]+b[2],"wrong support")
        simple["n"]+=1
        simple["equal"]+=a==b
        if not row["pos"]:
            simple.update(empty=1,agent_pixels=a[1],peer_pixels=b[1],agent_fp=int(a[1]>0),peer_fp=int(b[1]>0))
            continue
        margin=a[0]*(2*b[0]+b[1]+b[2])-b[0]*(2*a[0]+a[1]+a[2])
        name="win" if margin>0 else "loss" if margin<0 else "tie"
        simple[name]+=1
        if name!="tie" and len(examples[name])<3:
            examples[name].append(dict(id=k,domain=row["domain"],left=cm.f1(a),right=cm.f1(b)))
    need(simple["n"]==simple["win"]+simple["loss"]+simple["tie"]+simple["empty"],"invalid totals")
    fields=("n","win","tie","loss","empty","equal","agent_pixels","peer_pixels","agent_fp","peer_fp")
    return dict(examples=examples,**{f:simple[f] for f in fields})
def same_controls(grid,reference):
    need(grid.keys()==reference.keys(),"distinct fixed comparison keys")
    for k,r in grid.items():
        s=reference[k]
        need(all(r[q]==s[q] for q in ("domain","parent","pos","side")),"label mismatch")
        need(all(r["masks"][t]==s["masks"][t] for t in cm.FIXED),"fixed output changed")
def compare_one(root,tag):
    source=root/"deepseek"/tag;prior=root/"confirmation"/ROOTS[tag]
    bank=requests(source);baseline=requests(prior)
    data=cm.parse(source);other=cm.parse(prior)
    same_controls(data,other)
    counterpart="original" if tag=="dsbase" else "agent"
    for arm,match in (("original",counterpart),("rules","rules")):
        need(list(bank[arm])==list(baseline[match]),"sequence mismatch")
        for key,row in bank[arm].items():
            sibling=baseline[match][key]
            need(all(row[f]==sibling[f] for f in (*FIELDS,*KINDS,"receipt","selected","status","detected")),"baseline changed")
            if key in data:
                need(data[key]["masks"].get(arm)==other[key]["masks"].get(match),"paired anchor changed")
    for key,item in data.items():
        for arm in cm.VARIANTS:
            r=bank[arm][key];m=item["masks"]
            need(ct.truth(r,"binary_available")== (arm in m),"missing result")
            if arm in m:
                need(r["selected"] in TOOLS and m[arm]==m[cm.BASE[TOOLS[r["selected"]]]],"wrong actual prediction")
    score=read(source/"results.json")
    main=score["primary"]["checks"][0]
    stats=measurements(bank["agent"])
    need(stats["n"]==score["contacts"] and stats["rgb"]["binary_available"]==score["primary"]["n"],"RGB coverage")
    for k in ("correct_delivery","automatic","correct_task"):
        need(stats[k]==score["delivery"]["agent"]["overall"][k]["n"],"rate mismatch")
    return dict(coverage=stats,
       vs_fixed=pair_counts(data,"agent",main["best"]),vs_table=pair_counts(data,"agent",main["manual"]),
       vs_local=pair_counts(data,"agent","original"),vs_rule=pair_counts(data,"agent","rules"),
       decisions={arm:pm.compare(bank,"agent",arm) for arm in ("original","rules")},
       profile=ct.profile(list(bank["agent"].values())),sensors=ct.sensors(source,bank) if tag=="dsmix" else {})
def prefix(root=D):
    quick=root/"deepseek/sample100";whole=root/"deepseek/dsfresh";qwen=root/"confirmation/fresh"
    early=read(quick/"results.json");evidence=read(whole/"evidence.json")
    need(early["batch"]==evidence["web"]["dsfresh"]["batch"],"wrong prefix batch")
    dr=cm.read(quick,"decisions.csv")
    b=requests(whole);r=requests(qwen)
    ids=[v["id"]for v in dr]
    need(ids==list(b["agent"])[:100]==list(r["agent"])[:100]==early["order"] and len(ids)==100,"not first 100")
    for v in dr:
        key=v["id"];z=b["agent"][key]
        need(all(v[f]==z[f] for f in (*FIELDS,"selected","automatic","status")),"prefix input or delivery changed")
        need(v["delivery"]==z["correct_delivery"] and v["predicted"]==z["detected"],"goal drift")
        for arm in cm.VARIANTS:
            row=r[arm][key]
            need(all(v[arm+"_"+u]==row[w] for u,w in (("delivery","correct_delivery"),("auto","automatic"),("selected","selected"))),"other arm changed")
    obs=cm.parse(whole);refs=cm.parse(qwen)
    rows=cm.read(quick,"counts.csv")
    early_matrix={(v["id"],v["method"]):tuple(int(v[f])for f in ("tp","fp","fn","tn"))for v in rows}
    want={(k,arm):m for k in ids for arm,m in refs[k]["masks"].items()}
    want.update({(k,"deepseek"):obs[k]["masks"]["agent"] for k in ids if "agent" in obs[k]["masks"]})
    need(want==early_matrix and len(rows)==len(want),"prefix confusion counts changed")
    need(all(v["parent"]==obs[v["id"]]["parent"] and v["domain"]==obs[v["id"]]["domain"] for v in rows),"different parent")
    selected={k:obs[k] for k in ids}
    check=cm.view(selected,("agent",*cm.FIXED))["checks"][0]
    need(check==early["main"]["checks"][0],"different early scores")
    result=pair_counts(selected,"agent",check["best"])
    need((result["win"],result["tie"],result["loss"],result["empty"])==(47,13,2,38),"sample outcome changed")
    common=[v for v in selected.values() if {"rules","agent"}<=set(v["masks"])]
    scores={a:cm.f1(cm.plus(v["masks"][a] for v in common)) for a in ("rules","agent","table_bifa",*cm.BASE)}
    by_pixel=max(cm.BASE,key=lambda m:scores[m])
    need(len(common)==72 and by_pixel=="fixed_03" and all(r["domain"]!="land512" for r in common),"early overlap changed")
    return dict(requests=len(dr),entries=len(want),comparison=result,summary=check,
       common_rule=dict(n=len(common),best=by_pixel,micro=scores))
def compact(grid,arms,draws):
    view=cm.view(grid,arms,draws)
    if "undefined" in view:return {k:view[k]for k in ("n","undefined")}
    item=dict(n=view["n"],counts=view["counts"],f1={t:v["macro"]for t,v in view["summary"].items()},
              gap=view["versus"])
    if draws:item["bootstrap"]=view["bootstrap"]
    return item
def five(root,draws):
    names=("dsfresh","dsbase","qwen","qwenbase","rules")
    fresh=root/"confirmation/fresh";guided=root/"deepseek/dsfresh";base=root/"deepseek/dsbase"
    qb=requests(fresh);improved=requests(guided);original=requests(base)
    choices=dict(dsfresh=improved["agent"],dsbase=original["agent"],qwen=qb["agent"],qwenbase=qb["original"],rules=qb["rules"])
    grid=cm.parse(fresh);first=cm.parse(guided);second=cm.parse(base)
    same_controls(grid,first);same_controls(grid,second)
    for k,row in grid.items():
        m=row["masks"]
        for alias,src,arm in (("qwen",grid,"agent"),("qwenbase",grid,"original"),("dsfresh",first,"agent"),("dsbase",second,"agent")):
            v=src[k]["masks"].get(arm)
            if v is not None:m[alias]=v
        need(all(choices[arm][k]["question"]==choices["rules"][k]["question"] for arm in choices),"different goal")
    return dict(shared=compact(grid,names,draws),ds_change=compact(grid,names[:2],draws),
         arms={name:measurements(group)for name,group in choices.items()},
         differences={alias:pm.compare(choices,"dsfresh",alias) for alias in names[1:]})
def tiny(root=D,draws=0):
    fixed=fm.parse(root/"specialist/counts.csv")["fresh"]
    selected=root/"deepseek/dsfresh";obs=cm.parse(selected);meta=requests(selected)["agent"]
    need(set(fixed)==set(obs),"tiny reference coverage changed")
    for k,row in obs.items():
        ref=fixed[k];r=meta[k]
        need(all(row[key]==ref[key] for key in ("side","parent","domain","pos")) and
             all(ref["masks"][b]==row["masks"][b] for b in cm.BASE),"reference changed")
        row["masks"]["tiny"]=ref["masks"]["tiny"]
        valid=row["domain"] in fm.FOREST and r["selected"]=="rs_forestchat_detect_forest_changes" and ct.truth(r,"correct_delivery")
        if valid:need(row["masks"]["agent"]==row["masks"]["fixed_10"],"forest output switched")
        row["aligned"]=dict(agent=valid)
    return fm.one(obs,"agent",draws)
def nine(root):
    ds=requests(root/"deepseek/dsmix")
    tab,switch=pm.paired_rows(cm.read(root/"paired","joined.csv"),"joined")
    need(switch==882 and list(tab["agent"])==list(ds["agent"]) and len(tab["agent"])==1087,"wrong combined sequence")
    for k,z in ds["agent"].items():
        need(all(z[f]==tab["agent"][k][f] for f in FIELDS),"different mixed input")
        need(ds["original"][k]["receipt"]==tab["agent"][k]["receipt"],"different local run")
    all_runs=dict(dsmix=ds["agent"],qwen=tab["agent"],qwenbase=tab["original"],rules=tab["rules"])
    return dict(arms={a:measurements(q)for a,q in all_runs.items()},switches=switch,
         differences={alias:pm.compare(all_runs,"dsmix",alias)for alias in ("qwen","qwenbase","rules")},
         split_vs_joined=pm.compare(dict(split=ds["rules"],joined=tab["rules"]),"joined","split"))
def without_ci(obj):
    if isinstance(obj,dict):return {k:without_ci(v) for k,v in obj.items() if k not in ("ci","units","bootstrap")}
    return obj
def run(root=D,draws=0,create=False):
    output=root/"deepseek/comparisons.json"
    result=dict(prefix=prefix(root),five=five(root,draws),nine=nine(root),tiny=tiny(root,draws),
                groups={name:compare_one(root,name)for name in DSNAME})
    if create and draws==5000 and not output.exists():output.write_text(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n")
    archived=read(output)
    need(result==(archived if draws else without_ci(archived)),"changed combined comparisons")
    print("已核验前 100 条、五种调度的同批输入、九类同序交付和单模型补充对照。")
    return result
if __name__=="__main__":run(draws=5000 if "--bootstrap" in sys.argv else 0,create="--save" in sys.argv)
