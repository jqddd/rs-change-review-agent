"""Matched request-level outcomes across both panels. Never pool sensor segmentation scores."""
from monitor_score import *
from verify_mixed import check_workbench
from pathlib import Path
import recount

def yes(value):
    if value is True or value=="True":return True
    if value is False or value=="False":return False
    raise ValueError("invalid outcome flag")
def describe(rows):
    groups=defaultdict(list);phrases=defaultdict(list)
    for row in rows:
        groups[row["task"]].append(row);phrases[(row["task"],row["question"])].append(row)
    out=dict(requests=len(rows),goals=len(groups),questions=len(phrases))
    for key in ("correct_task","correct_delivery","automatic","has_product"):
        z={}
        for label in ("agent","rules"):
            k=label+"_"+key
            z[label]=dict(n=sum(row[k] for row in rows),by_request=float(np.mean([row[k] for row in rows])),
                 by_task=float(np.mean([np.mean([r[k] for r in values]) for values in groups.values()])),
                 by_question=float(np.mean([np.mean([r[k] for r in values]) for values in phrases.values()])))
        z.update(only_agent=sum(r["agent_"+key] and not r["rules_"+key] for r in rows),
            only_rules=sum(r["rules_"+key] and not r["agent_"+key] for r in rows),
            both=sum(r["rules_"+key] and r["agent_"+key] for r in rows),
            neither=sum(not r["rules_"+key] and not r["agent_"+key] for r in rows))
        check(z["only_agent"]+z["only_rules"]+z["both"]+z["neither"]==len(rows),"incomplete outcomes")
        out[key]=z
    return out
def combine_rows(panel,aa,bb):
    out=[]
    for a,b in zip(aa,bb,strict=True):
        check(all(a[k]==b[k] for k in ("id","task","question","source","domain")),"unmatched request")
        entry={k:a[k] for k in ("id","task","question","source","domain")};entry["panel"]=panel
        for name,row in (("agent",a),("rules",b)):
            for k in ("correct_task","correct_delivery","automatic","has_product"):
                entry[name+"_"+k]=yes(row[k])
            for k in ("selected","status","detected","eligible","receipt"):entry[name+"_"+k]=row[k]
        out.append(entry)
    return out
def duplicate_sensors(a,b):
    refs=approved_weights()
    x=Archive(a,refs).verify();y=Archive(b,refs).verify()
    check(x.name=="geoall" and y.name=="georule" and x.mode=="local" and y.mode=="rules","wrong panels")
    check(x.order==y.order and x.catalog==y.catalog and x.answers()==y.answers(),"changed requests")
    q=x.answers()
    first,fi,_=counters(x,q);second,si,_=counters(y,q)
    measure=defaultdict(list);comparison=[]
    for i,k in enumerate(x.order):
        g=q[k];u=g["domain"]
        p1=x.rows[k];p2=y.rows[k]
        a=mask_for(p1);b=mask_for(p2)
        both=(first[i]["correct_delivery"] and second[i]["correct_delivery"] and a is not None and b is not None)
        eq=None;diff=None
        if both:
            truth=readmask(pinned(Path(g["target"]),g["target_sha256"]))
            check(a.shape==b.shape==truth.shape,"sensor grid drift")
            eq=live(p1)[0]==live(p2)[0];diff=int(np.count_nonzero(a!=b))
            ok=(a!=255)&(b!=255)&(truth!=255)
            if ok.any():
                target=np.where(ok,truth,255)
                row=np.stack([counts_vec(p,target) for p in (a,b)])
                measure[u].append(row)
        comparison.append(dict(id=k,task=g["task"],source=g["source"],matched=bool(both),same_detector=eq,
                               different_pixels=diff))
    groups={}
    for u in sorted(set(g["domain"] for g in q.values())):
        z=measure[u]
        mm=np.stack(z).sum(0) if z else np.zeros((2,4),int)
        groups[u]=dict(n=len(z),agent=metric(mm[0]),rules=metric(mm[1]))
    check(fi["total"]==si["total"]==494,"incomplete sensor panel")
    return combine_rows("sensor",first,second),dict(groups=groups,agent=fi,rules=si,
           same=sum(r["same_detector"] is True for r in comparison),
           identical=sum(r["same_detector"] is True and r["different_pixels"]==0 for r in comparison)),comparison
def compare():
    proof=check_workbench(["control","mixed","sensors","sensorcheck"])
    base=D/"metrics/monitoring"/proof["mixed"]["batch"]
    left=combine_rows("rgb",recount.read(base/"decisions.csv"),recount.read(base/"rules.csv"))
    right,aux,verify=duplicate_sensors(proof["sensors"]["batch"],proof["sensorcheck"]["batch"])
    all_rows=left+right
    check(len({r["id"] for r in all_rows})==len(all_rows)==1087,"same input counted twice")
    data=dict(combined=describe(all_rows),rgb=describe(left),sensor=describe(right),mask_comparison=aux,
      by_task={u:describe([r for r in all_rows if r["task"]==u]) for u in sorted({r["task"] for r in all_rows})},
      protocol=sha(D/"protocol/SENSORS.md"),workbench=proof)
    check(len(data["by_task"])==9,"expected nine tasks")
    p=D/"metrics/combined";p.mkdir(exist_ok=True)
    save(p/"results.json",data)
    csvout(p/"requests.csv",all_rows)
    csvout(p/"repeated.csv",verify)
    print(data["combined"]["requests"],data["combined"]["questions"],"questions",data["combined"]["correct_delivery"])
    print("repeated sensor predictions",aux["same"],"pixel-identical",aux["identical"])
    return data
if __name__=="__main__":compare()
