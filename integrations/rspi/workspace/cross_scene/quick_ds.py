"""Read only the already finished first 100 workbench records. Never read later labels to choose the subset."""
from setup_tools import D,load,save,sha
from monitor_score import *
from confirm_reader import label,source
import confirm_math as cm
from ds_relay import history,inputs,make_payload
from ds_client import request
from mcp_services.cross_scene.followup import digest,context
from mcp_services.cross_scene.tasks import mixed_key
from pathlib import Path
import json,hashlib
W=D/"panels/10d8b7ef4c4fa363";B=D/"deepseek";C=D/"confirmation/fresh";Q=B/"sample100"
def run():
    cfg=load(pinned(D/"protocol/dsfresh.job.json",load(B/"lock.json")["jobs"]["dsfresh"]))
    entries=load(pinned(D/"protocol/dsfresh.entries.json",cfg["entries"]))
    order=cfg["order"][:100]
    check(order==sorted(entries,key=mixed_key)[:100] and len(order)==100,"sample")
    records={k:load(W/"decisions"/(k+".json")) for k in order}
    approved=approved_weights();ex={};api=Counter()
    known=history()[1];spec=inputs();hist=load(D/"confirmation/history.json")["f1"]
    hashes={}
    for k,row in records.items():
        folder=W/"live"/k
        validate(entries[k])
        for p,h in row["files"].items():pinned(folder/p,h)
        calls=load(folder/"invocations.json")
        check([v["tool"] for v in calls]==[v["tool"] for v in row["calls"]],"wrong MCP")
        planners=load(folder/"planner.json")
        for idx,z in enumerate(planners):
            data=z["data"]
            base=spec["task" if not idx else "choose"]
            add,kind=context(data,hist)
            if idx and data["features"]:
                profile=next(v["result"]["diagnostics"] for v in calls if v["tool"]=="rs_analyze_image_pair")
                src={p:{key:u for key,u in profile[p]["features"].items() if isinstance(u,(int,float))}for p in ("before","after")}
                check(src==data["features"],"wrong candidate data");data["features"]=src
            uid,msg=make_payload(spec,request("dsfresh",k,idx,base+add,data));t=known[uid]
            check(z["mode"]=="deepseek" and z["raw"]==t["raw"] and t["request"]==hashlib.sha256(msg).hexdigest() and digest(z["raw"])==t["response"],"API evidence")
            api.update(requests=1,choices=int(bool(idx)),upper=t["upper"],input=t["input"],output=t["output"])
        hashes[k]=sha(W/"decisions"/(k+".json"))
        if row["deliveries"]:
            d=row["deliveries"][0];tool=d["tool"]
            found=next(c for c in calls if c["tool"]==tool and c["ok"])
            detector(folder,entries[k],found,d["artifacts"],approved)
            ex[k]=d
    answers=load(pinned(D/"protocol/dsfresh.answers.json",cfg["evidence_key"]))
    prev=load(C/"evidence.json")
    check(prev["counts"]==sha(C/"counts.csv") and prev["requests"]==sha(C/"requests.csv"),"fixed data")
    prior=cm.parse(C);grid={k:prior[k] for k in order}
    original={a:{v["id"]:v for v in cm.read(C,"requests.csv") if v["arm"]==a}for a in ("agent","rules","original")}
    check(list(original["agent"])[:100]==order,"wrong order")
    ctl=D/"panels"/prev["web"]["nextcontrol"]["batch"]
    closed=load(pinned(ctl/"closed.json",prev["executions"]["nextcontrol"]["receipt"]))
    info=[];total=Counter();flat=[]
    for at,k in enumerate(order,1):
        a=answers[k];r=records[k];m=grid[k]["masks"]
        y=readmask(pinned(Path(a["target"]),a["target_sha256"]))
        control=load(pinned(ctl/f"records/{k}.json",closed["receipts"][k]))
        for j,tool in enumerate(entries[k]["controls"]):
            c=control["controls"][tool];f=c["outputs"]["mask_label"]
            mask=readmask(pinned(Path(f),c["artifacts"][f]))
            tag=cm.BASE[j*3 if a["size"]==256 else j]
            check(tuple(counts_vec(mask,y))==m[tag],"control mismatch");total["controls"]+=1
        d=ex.get(k);intent=r["intent"] or {}
        ok=bool(d and intent.get("task")==a["task"] and intent.get("operation")=="detect" and intent.get("requirement")=="standard")
        automatic=ok and r["status"]=="completed"
        selection=d["tool"] if d else ""
        if d and "mask_label" in d["artifacts"]:
            f=d["artifacts"]["mask_label"];pred=readmask(pinned(Path(f),r["artifacts"][f]))
            check(np.array_equal(pred,readmask(control["controls"][selection]["outputs"]["mask_label"])),"different detector output")
            m["deepseek"]=tuple(map(int,counts_vec(pred,y)))
        total.update(correct=ok,auto=automatic,identified=intent.get("task")==a["task"],products=bool(d),reviews=r["status"]=="needs_review")
        val=dict(i=at,id=k,question=entries[k]["question"],source=a["source"],domain=a["domain"],task=a["task"],predicted=intent.get("task"),
                 selected=selection,delivery=ok,automatic=automatic,status=r["status"],decision=hashes[k])
        for arm in original:
            old=original[arm][k]
            val[arm+"_delivery"]=old["correct_delivery"];val[arm+"_auto"]=old["automatic"];val[arm+"_selected"]=old["selected"]
        info.append(val)
        for method,counts in m.items():
            flat.append(dict(id=k,domain=a["domain"],parent=grid[k]["parent"],method=method,**dict(zip(FIELDS,counts))))
    main=cm.view(grid,("deepseek",*cm.FIXED),5000)
    check("checks" in main,"insufficient coverage")
    comparisons={};coverage={}
    for arm,met in original.items():
        coverage[arm]={field:sum(met[k][field]=="True" for k in order)for field in ("correct_delivery","automatic","binary_available","correct_task")}
        comparisons[arm]=cm.view(grid,("deepseek",arm,*cm.FIXED),5000)
    common=cm.view(grid,("deepseek","agent","rules","original",*cm.FIXED))
    result=dict(main=main,compared=comparisons,common=common,delivery=coverage,total=dict(total),usage=dict(api),batch=W.name,order=order,
          refs=prev["web"]["nextcontrol"]["task"],parents=len(set((a["domain"],a["parent"])for a in grid.values())))
    Q.mkdir(exist_ok=True)
    csvout(Q/"decisions.csv",info);csvout(Q/"counts.csv",flat)
    save(Q/"results.json",result)
    print(total,api,main["n"],main["checks"][0],main["bootstrap"]["best"])
    print(coverage)
    for arm,v in comparisons.items():print(arm,v["n"],v.get("undefined"),{u:round(s["macro"],6) for u,s in v.get("summary",{}).items() if u in ("deepseek",arm,v.get("checks",[{}])[0].get("best"))})
    print("common",common["n"],common.get("undefined"))
if __name__=="__main__":run()
