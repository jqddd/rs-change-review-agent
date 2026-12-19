"""Re-evaluate frozen CARGO heads from image-derived features on a CPU, without importing CUDA workers."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys
import json
import uuid

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.m3_eval.loretta_inputs import BASE,RESULT,REPORT,sha,read,ensure,save
from scripts.m3_eval.cargo_bridge import author,torch
from scripts.m3_eval.cargo_logits import stem

def digest_map(path):
    return {s.split("  ",1)[1]:s.split("  ",1)[0] for s in path.read_text("utf-8").splitlines()}

def features(arm):
    idx=read(RESULT/"index.json")
    info=read(BASE/"sealed.json")
    ensure(sha(RESULT/"index.json")==info["input"],"Detector index changed")
    sets={"levir":[],"s2looking":[]}
    for parent,digest in idx["tiles"].items():
        path=RESULT/(stem(parent)+".json")
        ensure(sha(path)==digest,"Feature shard changed")
        z=read(path)
        if z["role"]!="holdout":continue
        ensure(z["parent"]==parent and not z["development"],"Invalid sample split")
        dest=sets[parent.split("/")[0]]
        dest.extend(q for q in z["features"] if q["arm"]==arm)
    ensure([len(rows) for rows in sets.values()]==[3600,1440],"Expected 5,040 cases")
    return info,sets

@torch.inference_mode()
def run(arm,mode,pooled):
    info,domains=features(arm)
    decisions={}
    for domain,rows in domains.items():
        use="pooled" if pooled else domain
        name=arm+"_"+use+"_"+mode+"_3407"
        path=BASE/"models"/(name+".pth")
        head=next(q for q in info["models"] if q["name"]==name)
        ensure(sha(path)==head["sha256"],"Wrong weight file")
        model=torch.load(path,map_location="cpu",weights_only=True)
        v=author.feature_matrix([q["values"] for q in rows],model["feature_names"])
        p=author.selector_probability(model,v)
        tau=model["tau"] if model["tau"] is not None else float("inf")
        for q,prob in zip(rows,p.tolist(),strict=True):
            take=q["state"]=="ready" and author.choose("selector",{},prob,tau)=="estimated"
            decisions[q["case"]]=(take,prob)
    ensure(len(decisions)==5040,"Unexpected duplicates")
    # This is a replay of existing counts. Label-derived figures are joined only after decisions.
    path=REPORT/"windows.csv"
    ensure(sha(path)==digest_map(REPORT/"SHA256SUMS")["windows.csv"],"Archived results changed")
    keys=arm+"_"+("pooled_" if pooled else "")+mode
    changed=0
    eps=0.
    candidate_count=0
    sums={name:[0,0,0] for name in ("raw","m3","mac_replay")}
    lines=[]
    with path.open("r",encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            take,prob=decisions.pop(r["case"])
            old=(r[keys]=="True")
            changed+=int(take!=old)
            eps=max(eps,abs(prob-float(r[keys+"_p"])))
            lines.append(dict(case=r["case"],probability=prob,choice=take,original=old))
            if r["mixed"]!="True":continue
            candidate_count+=int(take)
            for policy,src in (("raw","raw"),("m3","m3"),("mac_replay",arm if take else "raw")):
                for j,key in enumerate(("tp","fp","fn")):
                    sums[policy][j]+=int(r[src+"_"+key])
    ensure(not decisions and len(lines)==5040,"Reference mismatch")
    scores={}
    for k,(tp,fp,fn) in sums.items():
        scores[k]=dict(f1=2*tp/(2*tp+fp+fn),iou=tp/(tp+fp+fn),tp=tp,fp=fp,fn=fn)
    result=dict(arm=arm,mode=mode,pooled=pooled,torch=str(torch.__version__),n=len(lines),different_actions=changed,
                max_score_difference=eps,mixed_cases=1008,used=candidate_count,scores=scores)
    path=ROOT/"outputs/mac-replay"/(datetime.now().strftime("%Y%m%d-%H%M%S-")+uuid.uuid4().hex[:8])
    path.mkdir(parents=True,exist_ok=False)
    save(path/"summary.json",result)
    with (path/"cases.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(lines[0]))
        w.writeheader()
        w.writerows(lines)
    print(json.dumps(result,indent=2),flush=True)
    print("CPU replay of cached features, not a new detection run.",path,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=("global","dense","hybrid"),default="global")
    p.add_argument("--mode",choices=("geo","full"),default="full")
    p.add_argument("--pooled",action="store_true")
    args=p.parse_args()
    run(args.arm,args.mode,args.pooled)
