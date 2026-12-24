"""Arithmetic for the single-model RGB supplement. Recounts need only the integer CSV."""
from collections import Counter,defaultdict
import math,sys,json,csv
from pathlib import Path
import confirm_math as cm
from confirm_math import need
FOREST={"forest","forest480"}
SNAPSHOTS={"first":("original",),"fresh":("original","agent")}
SEED=20261224
def observed(values):
    if not values:return ""
    return "/".join(str(int(a)) for a in values)
def extract(raw):
    x=tuple(int(n) for n in raw.split("/"))
    need(len(x)==4 and min(x)>=0,"invalid confusion data")
    return x
def parse(file):
    result={k:{} for k in SNAPSHOTS}
    with Path(file).open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            panel=r["panel"];code=r["id"];d=r["domain"];side=int(r["side"])
            z=result[panel];need(code not in z and d in cm.SPLITS and r["parent"],"duplicate ID")
            need(side==(256 if d in cm.SMALL else 512) and int(r["windows"])==(side//256)**2,"bad mask support")
            masks={m:extract(r[m]) for m in ("original","agent","tiny",*cm.BASE) if r[m]}
            need(all(m in masks for m in ("tiny",*cm.BASE)),"missing fixed result")
            need((panel=="fresh" or "agent" not in masks),"unregistered arm")
            pos=int(r["pos"])
            need(all(sum(x)==side**2 and x[0]+x[2]==pos for x in masks.values()),"labels or sizes differ")
            for j,model in enumerate(cm.BASE):
                need(masks[model]==masks[cm.BASE[(j//3)*3 if side==256 else j%3]],"unstable size model")
            flags={}
            for m in SNAPSHOTS[panel]:
                if m in masks:need(any(masks[m]==masks[model] for model in cm.BASE),"delivered detector mismatch")
                flag=r[m+"_forest"]
                need(flag in ("0","1"),"invalid forest indicator")
                if flag=="1":need(d in FOREST and m in masks and masks[m]==masks["fixed_10"],"unexpected forest choice")
                flags[m]=(flag=="1")
            z[code]=dict(parent=r["parent"],side=side,domain=d,pos=pos,masks=masks,aligned=flags)
    need(len(result["first"])==593 and len(result["fresh"])==966 and not set(result["first"])&set(result["fresh"]),"scope drift")
    for k,counts in (("first",{256:405,512:188}),("fresh",{256:646,512:320})):
        need(Counter(x["side"]for x in result[k].values())==counts,"wrong size counts")
    return result
def duels(rows,m):
    wins=ties=losses=0
    negative=Counter(empty=0,agent_false=0,tiny_false=0,agent_pixels=0,tiny_pixels=0)
    examples={"agent":[],"tiny":[]}
    for key,r in rows.items():
        a,b=r["masks"][m],r["masks"]["tiny"]
        if not r["pos"]:
            negative.update(empty=1,agent_false=int(a[1]>0),tiny_false=int(b[1]>0),agent_pixels=a[1],tiny_pixels=b[1])
            continue
        margin=a[0]*(2*b[0]+b[1]+b[2])-b[0]*(2*a[0]+a[1]+a[2])
        if margin==0:ties+=1;continue
        better="agent" if margin>0 else "tiny"
        if margin>0:wins+=1
        else:losses+=1
        if len(examples[better])<3:
            examples[better].append(dict(id=key,domain=r["domain"],agent=cm.f1(a),tiny=cm.f1(b)))
    return dict(wins=wins,ties=ties,losses=losses,positive=wins+ties+losses,negative=dict(negative),examples=examples)
def comparison(rows,m,draws=0,lower=False):
    v=cm.view(rows,(m,"tiny",*cm.BASE),0,bound=lower)
    need("undefined" not in v and len(rows)>0,"empty comparison")
    scores=v["summary"]
    best=max(cm.BASE,key=lambda x:scores[x]["macro"])
    a=scores[m];b=scores["tiny"]
    out=dict(n=v["n"],counts=v["counts"],unanswered=len(rows)-sum(m in r["masks"] for r in rows.values()),
        a=a,tiny=b,best=best,top=scores[best]["macro"],gap=a["macro"]-b["macro"],top_gap=a["macro"]-scores[best]["macro"])
    if draws:
        series=[r for r in rows.values() if m in r["masks"]]
        need(len(series)==v["n"] and not lower,"unsupported resampling")
        result=cm.resample(series,cm.domain_order(rows),(m,"tiny"),draws,SEED)
        out["ci"]=result["paired"]["tiny"];out["units"]=result["units"]
    return out
def one(rows,m,draws):
    forest={k:r for k,r in rows.items() if r["domain"] in FOREST}
    present={k:r for k,r in forest.items() if m in r["masks"]}
    hit={k:r for k,r in present.items() if r["aligned"][m]}
    direct={k:r for k,r in rows.items() if r["side"]==256}
    main=comparison(rows,m,draws)
    obj=dict(total=len(rows),main=main,lower=comparison(rows,m,lower=True),native=comparison(direct,m),
         forest_n=len(forest),forest_lower=comparison(forest,m,lower=True),common_forest=comparison(forest,m,draws),
         selected=comparison(hit,m,draws),all_cases=duels(present,m),selected_cases=duels(hit,m))
    need(obj["all_cases"]["positive"]+obj["all_cases"]["negative"]["empty"]==len(present),"comparison totals")
    need(obj["selected_cases"]["positive"]+obj["selected_cases"]["negative"]["empty"]==len(hit),"selected totals")
    return obj
def summarize(file,draws=5000):
    both=parse(file)
    return {name+"_"+m:one(both[name],m,draws) for name,methods in SNAPSHOTS.items() for m in methods}
def without_ci(x):
    if isinstance(x,dict):return {k:without_ci(v) for k,v in x.items() if k not in ("ci","units")}
    return x
def verify(folder,draws=0):
    obj=summarize(folder/"counts.csv",draws)
    saved=json.loads((folder/"results.json").read_text())
    need(obj==(saved if draws else without_ci(saved)),"changed TinyCD comparison")
    for label,v in obj.items():
        main=v["main"];forest=v["selected"];cases=v["selected_cases"]
        print(f'{label}  n={main["n"]}  F1 {main["a"]["macro"]:.4%} vs TinyCD {main["tiny"]["macro"]:.4%}  best by size {main["top"]:.4%}')
        print(f'Forest n={forest["n"]}  F1 {forest["a"]["macro"]:.4%} vs {forest["tiny"]["macro"]:.4%}  positive win/tie/loss {cases["wins"]}/{cases["ties"]}/{cases["losses"]}')
    return saved
if __name__=="__main__":verify(Path(__file__).resolve().parent/"specialist",5000 if "--bootstrap" in sys.argv else 0)
