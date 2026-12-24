"""Post-hoc rule/LMM comparisons. Offline policies have no access to image IDs or truth at routing time."""
import collections,hashlib,json,re,sys
from pathlib import Path
import confirm_math as cm
from confirm_math import need
from contribution import CANDIDATES,BIFA,CF
D=Path(__file__).resolve().parent
B=D/"scheduling"
PINS="44ed667d3ea4188a66be8340fbde7aa75d56f293924a756a6607a63ec0d92043"
POLICY=("rules","agent","manifest","single")
def filehash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def vocabulary(path):
    need(filehash(path)==PINS,"unregistered cues")
    return json.loads(path.read_bytes())
def route(form,question,words):
    # Positional priority is inherited from the unmodified keyword selector.
    need(form in {"manifest","pair"},"invalid input type")
    hit=[idx for idx,pattern in words if re.search(pattern,question,re.I)]
    goal=f"T{hit[0]:02d}" if hit else "unknown"
    return goal,dict(rules="rules",agent="agent",manifest="rules" if form=="manifest" and hit else "agent",
                     single="rules" if len(hit)==1 else "agent")
def calc(folder,forms,history,draws=0):
    fixed=cm.parse(folder)
    rows=cm.read(folder,"requests.csv")
    bank={a:{r["id"]:r for r in rows if r["arm"]==a} for a in ("agent","rules")}
    order=list(bank["agent"])
    need(order==list(bank["rules"]) and len(order) in (966,1087),"input order")
    only_rgb=set(fixed)
    schedule={}
    for k in order:
        spec=forms["forms"][k]
        goal,use=route(spec["form"],spec["question"],forms["patterns"])
        need(all(spec["question"]==arm[k]["question"]for arm in bank.values()),"wrong prompt")
        need(goal==bank["rules"][k]["detected"],"rule differs")
        need((k in only_rgb)==(spec["form"]=="pair"),"different type")
        schedule[k]=use
    all_masks={k:v for k,v in fixed.items() if {"rules","agent"}<=set(v["masks"])}
    measured={}
    best=max(history["f1"],key=history["f1"].get)
    need(best==BIFA and set(history["f1"])==CANDIDATES,"switched reference")
    for name in POLICY:
        scorebook={}
        c=collections.Counter()
        combined=[]
        for k in order:
            branch=schedule[k][name]
            r=bank[branch][k]
            c[branch+"_uses"]+=1
            c["api"]+=int(r["planner_calls"]) if branch=="agent" else 0
            c["model_calls"]+=int(r["model_calls"])
            c["mcps"]+=int(r["mcps"])
            if set(r["candidates"].split(" | "))==CANDIDATES:
                c["duo"]+=1
                if r["selected"]==best:c["consistent"]+=1
                if branch=="agent":
                    c["duo_language"]+=1
                    if r["selected"]==best and int(r["planner_calls"])==2:c["consistent_language"]+=1
            for flag in ("correct_task","correct_delivery","automatic","binary_available","has_product"):
                c[flag]+=r[flag]=="True"
            if k in fixed:
                data=fixed[k];m=data["masks"]
                resolved={f:m[f] for f in cm.FIXED}
                if branch in m:resolved["agent"]=m[branch]
                scorebook[k]=dict(data,masks=resolved)
                c["rgb_delivery"]+=r["correct_delivery"]=="True"
            combined.append(dict(r,arm="agent"))
        p=cm.view(scorebook,("agent",*cm.FIXED),draws if name=="rules" else 0)
        l=cm.view(scorebook,("agent",*cm.FIXED),bound=True)
        common=cm.view({k:scorebook[k] for k in all_masks},("agent",*cm.FIXED))
        need("checks" in p and "checks" in common,"missing task strata")
        details={flag:c[flag] for flag in ("rules_uses","agent_uses","api","model_calls","mcps","correct_task","correct_delivery","automatic",
           "binary_available","has_product","rgb_delivery","duo","consistent","duo_language","consistent_language")}
        details.update(missed=len(order)-c["has_product"],off_target=c["has_product"]-c["correct_delivery"])
        measured[name]=dict(stats=details,n=p["n"],primary=p["checks"][0],by_goal=p["summary"]["agent"]["by_goal"],
           lower=l["checks"][0],shared=common["checks"][0],shared_n=common["n"])
        if draws and name=="rules":measured[name]["bootstrap"]=p["bootstrap"]["best"]
        if name in ("agent","rules"):
            key="agent" if name=="agent" else "rules"
            expected=cm.view(fixed,(key,*cm.FIXED))["checks"][0]
            need(measured[name]["primary"]==expected,"direct result changed")
    return dict(requests=len(order),rgb=len(fixed),matched=len(all_masks),measurements=measured)
def collect(folder,forms,history,target,draws):
    result=calc(folder,forms,history,draws)
    if target.exists():
        saved=json.loads(target.read_bytes())
        if not draws:saved["measurements"]["rules"].pop("bootstrap")
        need(saved==result,"changed scheduling result")
    else:
        need(draws==5000,"missing full analysis")
        target.write_text(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+"\n")
    print(target.name,"all",result["requests"],"shared",result["matched"])
    for name,v in result["measurements"].items():
        s=v["stats"];p=v["primary"]
        print(name,s["correct_delivery"],s["automatic"],s["api"],v["n"],round(100*p["agent"],3),round(100*p["fixed"],3),
              round(100*v["shared"]["agent"],3),"history",s["consistent"],s["duo"])
    return result
if __name__=="__main__":
    forms=vocabulary(B/"forms.json")
    hist=json.loads((D/"confirmation/history.json").read_bytes())
    mode=sys.argv[1]
    need(mode in ("agent","dsfresh","mix","dsmix"),"mode")
    p=D/{"agent":"confirmation/fresh","mix":"confirmation/development","dsfresh":"deepseek/dsfresh","dsmix":"deepseek/dsmix"}[mode]
    collect(p,forms,hist,B/(mode+".json"),5000)
