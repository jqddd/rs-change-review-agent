"""Join the label-blind, verified single-model supplement to both prior mixed queues."""
from fixed_publish import raw,proof,check,D,P,NAME,load,save,sha,pinned,csvout,HASH
from mcp_services.cross_scene.fixed_building import array
from mcp_services.cross_scene.tasks import TREES
from monitor_score import counts_vec,readmask
from verify_mixed import registration
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import fixed_math as fm
from fixed_math import cm
import json
ORIGINAL=D/"metrics/monitoring/a16768da247d3fb1"
FRESH=D/"confirmation/fresh"
def reference(panel):
    if panel=="fresh":
        q=cm.parse(FRESH)
        decisions={(v["id"],v["arm"]):v for v in cm.read(FRESH,"requests.csv") if v["arm"] in ("original","agent")}
    else:
        q={}
        common={(r["id"],r["method"]):r for r in cm.read(ORIGINAL,"counts.csv")}
        for r in cm.read(ORIGINAL,"worst_bound_counts.csv"):
            k=r["id"];m=r["method"];d=r["domain"];p=r["parent"]
            if m not in ("agent",*cm.BASE):continue
            counts=tuple(int(r[name]) for name in ("tp","fp","fn","tn"))
            slot=q.setdefault(k,dict(parent=p,domain=d,pos=counts[0]+counts[2],side=256 if d in cm.SMALL else 512,masks={}))
            check(slot["parent"]==p and slot["domain"]==d and slot["pos"]==counts[0]+counts[2],"mismatched labels")
            if (k,m) in common:check(r==common[k,m],"first common reference changed")
            elif m=="agent":
                check(counts==(0,slot["side"]**2-slot["pos"],slot["pos"],0),"invalid worst bound");continue
            alias="original" if m=="agent" else m
            check(alias not in slot["masks"],"duplicate arm")
            slot["masks"][alias]=counts
        decisions={(v["id"],"original"):v for v in cm.read(ORIGINAL,"decisions.csv")}
    check(len(decisions)==len(q)*len(fm.SNAPSHOTS[panel]),"missing decisions")
    return q,decisions
def combine(panel,k,grid,decisions,detector):
    s=grid[k]
    check(sum(detector)==s["side"]**2 and detector[0]+detector[2]==s["pos"],"different label count")
    row=dict(panel=panel,id=k,domain=s["domain"],parent=s["parent"],side=s["side"],windows=(s["side"]//256)**2,pos=s["pos"],
             tiny=fm.observed(detector))
    for arm in ("original","agent"):
        row[arm]=fm.observed(s["masks"].get(arm));row[arm+"_forest"]=0
        if arm in fm.SNAPSHOTS[panel]:
            detail=decisions[k,arm]
            check(detail["domain"]==s["domain"] and (detail["binary_available"]=="True")==bool(row[arm]),"availability drift")
            row[arm+"_forest"]=int(s["domain"] in fm.FOREST and detail["selected"]==TREES and detail["correct_delivery"]=="True")
    for arm in cm.BASE:row[arm]=fm.observed(s["masks"][arm])
    return row
def evaluate():
    cert=proof()
    base,closed,rows=raw(cert["batch"])
    lock=load(P/"lock.json")
    for path,h in lock["references"].items():pinned(D/path,h)
    prepared=[];support={}
    for panel,job in (("first","mixedlocal"),("fresh","nextagent")):
        q,details=reference(panel)
        cfg=load(D/f"protocol/{job}.job.json")
        answers=load(pinned(D/f"protocol/{job}.answers.json",cfg["evidence_key"]))
        check(set(q)==set(answers)=={k for k,b in rows.items() if b["cohort"]==job},"wrong IDs")
        for k in cfg["order"]:
            r=rows[k];a=answers[k]
            check(r["side"]==a["size"] and str(a["parent"])==q[k]["parent"] and a["domain"]==q[k]["domain"],"wrong parent")
            y=readmask(pinned(Path(a["target"]),a["target_sha256"]))
            m=array(pinned(Path(r["mask"]),r["files"][r["mask"]]))
            check(y.shape==m.shape and np.isin(y,[0,1]).all(),"wrong grid")
            tp,fp,fn,tn=(int(v) for v in counts_vec(m,y))
            check(tp==int(((m==1)&(y==1)).sum()) and tp+fp==r["positives"] and tn==int(((m==0)&(y==0)).sum()),"miscount")
            prepared.append(combine(panel,k,q,details,(tp,fp,fn,tn)))
        support[panel]=dict(n=len(q),available={arm:sum(arm in s["masks"] for s in q.values())for arm in fm.SNAPSHOTS[panel]})
    folder=P
    check(not (folder/"results.json").exists(),"already archived")
    csvout(folder/"counts.csv",prepared)
    obj=fm.summarize(folder/"counts.csv")
    for key,value in obj.items():
        main=value["main"];panel,arm=key.split("_")
        check(main["n"]==support[panel]["available"][arm],"support")
        if panel=="first":
            check(main["n"]==573 and round(main["a"]["macro"]*100,2)==54.59 and round(main["top"]*100,2)==58.49,"first check")
        else:
            ref=load(FRESH/"results.json")["primary" if arm=="agent" else "original"]
            check(abs(ref["checks"][0]["agent"]-main["a"]["macro"])<1e-12 and abs(ref["checks"][0]["fixed"]-main["top"])<1e-12,"fresh check")
    save(folder/"results.json",obj)
    save(folder/"evidence.json",dict(analysis=sha(P/"lock.json"),web=cert,receipts=sha(base/"closed.json"),weight=HASH,
          coverage=support,windows=closed["windows"],sizes=closed["sizes"],counts=sha(folder/"counts.csv"),results=sha(folder/"results.json")))
    fm.verify(folder,5000)
if __name__=="__main__":evaluate()
