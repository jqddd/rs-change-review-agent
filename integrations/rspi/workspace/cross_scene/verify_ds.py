"""Recount the authorized public provider panels without a key or network."""
from pathlib import Path
import json,hashlib,sys,math,collections
import verify_followup as vf
import confirm_math as cm
B=Path(__file__).resolve().parent/"deepseek"
NAMES=("dsfresh","dsmix","dsbase")
LOCK="1a49fc0798a18e31274ffc9b56a3b80e84e68af1afed677be4a21d903d239ff7"
def run(base=B,draws=0,names=NAMES):
    totals=collections.Counter();runs={}
    for nm in names:
        root=base/nm
        ev=vf.doc(root/"evidence.json")
        r=vf.directory(root,"development" if nm=="dsmix" else "fresh",draws)
        usage=ev["api"]["usage"]
        cm.need(ev["analysis"]==LOCK and ev["name"]==nm,"different experiment")
        cm.need(usage["hits"]+usage["misses"]==usage["input"] and usage["upper"]==4*usage["hits"]+200*usage["misses"]+800*usage["output"],"invalid estimate")
        rows=cm.read(root,"requests.csv")
        calls=[a for a in rows if a["arm"]=="agent"]
        cm.need(len(calls)==r["contacts"] and sum(int(v["planner_calls"])for v in calls)==usage["api"],"missing API responses")
        cm.need(all(v["part"]==nm and v["prompts"].split(",")[0]==("unchanged" if nm=="dsbase" else "contract")for v in calls),"mixed prompts")
        paired={}
        for arm in ("agent","original"):
            z=[a for a in rows if a["arm"]==arm]
            cm.need([v["id"] for v in z]==[v["id"] for v in calls],"request order mismatch")
            paired[arm]=z
        for term in ("correct_task","correct_delivery","automatic"):
            counts=collections.Counter(term+"_"+str(int(a[term]=="True"))+str(int(b[term]=="True"))for a,b in zip(paired["agent"],paired["original"],strict=True))
            cm.need(all(ev["equality"].get(k,0)==n for k,n in counts.items()),"paired choices")
        cm.need(ev["equality"]["goal_prompt_pairs"]==r["contacts"],"prompt drift")
        cm.need(sum(ev["api"]["served"].values())==usage["api"],"unexpected providers")
        totals.update(usage);runs[nm]=r
    cm.need(totals["upper"]<=1_000_000_000,"unexpected cost")
    return runs
if __name__=="__main__":
    sys.path.insert(0,str(B.parent))
    run(draws=5000 if "--bootstrap" in sys.argv else 0)
