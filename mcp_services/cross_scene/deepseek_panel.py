"""Additional registered RSPi planner. The local MCP process never receives a credential."""
import asyncio,argparse,hashlib,json,time,sys
from collections import Counter
from pathlib import Path
from mcp.server.fastmcp import FastMCP
from .tasks import (D,Each,Pool,check,close_run,load,mixed_key,pinned,root_for,save,sha,tools,validate,run_adaptive)
from .followup import context,digest,GUIDE
from ds_client import BASE,fetch,request,ask_local
class Remote:
    def __init__(self,arm,key,history):
        self.arm=arm;self.key=key;self.history=history
        self.calls=[];self.proof=[]
    def chat(self,messages):
        system,user=messages
        check(system["role"]=="system" and user["role"]=="user","unexpected roles")
        body=json.loads(user["content"]);idx=len(self.calls)
        check((idx==0)==("question" in body),"unexpected sequence")
        prefix=system["content"]
        extra,kind=context(body,self.history) if self.history else ("","unchanged")
        start=time.monotonic()
        r=fetch(request(self.arm,self.key,idx,prefix+extra,body))
        t=r["ticket"];raw=t["raw"]
        check(t["uid"]==self.arm+"-"+self.key+"-"+str(idx) and t["response"]==digest(raw),"wrong reply")
        self.calls.append(dict(mode="deepseek",prompt_sha256=digest(prefix),data=body,raw=raw,seconds=time.monotonic()-start))
        self.proof.append(dict(type=kind,base=digest(prefix),effective=digest(prefix+extra),extra=digest(extra),
            data=digest(json.dumps(body,ensure_ascii=False,sort_keys=True)),response=digest(raw),
            bill={k:v for k,v in t.items() if k!="raw"},restored=r["restored"]))
        return raw
def live_one(pool,folder,entry,model):
    validate(entry)
    bridge=pool.bridge(folder)
    llm=Each(model)
    trace=run_adaptive(bridge,llm,entry["question"],**entry["inputs"],confirm_alignment=True)
    check(llm.goals==1 and len(model.calls)==llm.goals+llm.choices,"incomplete paid response")
    save(folder/"planner.json",model.calls)
    save(folder/"prompt-evidence.json",model.proof)
    validate(entry)
    if not (folder/"invocations.json").is_file():save(folder/"invocations.json",[])
    return dict(status=trace["status"],reason=trace.get("reason"),intent=trace.get("intent"),decisions=trace.get("decisions",[]),
         precheck=[a["candidates"] for a in trace.get("prechecks",[])],calls=trace["stages"],
         deliveries=trace["deliveries"],artifacts={v["path"]:v["sha256"] for call in bridge.invocations for v in call.get("verified_artifacts",[])},
         files={name:sha(folder/name) for name in ("adaptive_result.json","invocations.json","planner.json")})
async def run(name,batch,key):
    cfg,root,receipt=root_for(name,batch,key,"panels")
    check(cfg["mode"]=="deepseek" and not cfg["fixed"] and cfg["reset_after"]==1024,"unknown arm")
    state=ask_local(dict(action="status"))
    check(state["ok"] and not state["stopped"],"session unavailable")
    if name!="dsprobe":
        check(load(BASE/"pilot-ok.json")["valid"]==9,"pilot required")
    history=load(pinned(D/"confirmation/history.json",cfg["history"]))["f1"] if cfg["history"] else None
    check(bool(history)==(name!="dsbase"),"wrong comparison")
    catalog=load(pinned(D/f"protocol/{name}.entries.json",cfg["entries"]))
    order=sorted(catalog,key=mixed_key)
    check(order==cfg["order"] and len(catalog)==cfg["count"],"queue mismatch")
    services,t=tools()
    rows={};status=Counter();receipts={};evidence={};cost=Counter()
    start=time.monotonic()
    step=cfg["reset_after"]
    for i in range(0,len(order),step):
        work=root/"services"/str(i);work.mkdir(parents=True)
        pool=Pool(work,services,t)
        try:
            for k in order[i:i+step]:
                model=Remote(name,k,history)
                folder=root/"live"/k
                row=await asyncio.to_thread(live_one,pool,folder,catalog[k],model)
                evidence[k]=sha(folder/"prompt-evidence.json")
                for rec in model.proof:
                    cost.update({key:rec["bill"][key] for key in ("input","output","hits","misses","upper")})
                    cost.update(dict(restored=int(rec["restored"]),api=1))
                rows[k]=dict(id=k,live=row,controls={})
                save(root/"decisions"/(k+".json"),row)
                receipts[k]=sha(root/"decisions"/(k+".json"))
                status[row["status"]]+=1
                if len(rows)%20==0 or len(rows)==1 or len(rows)==len(order) or name=="dsprobe":
                    print("routed",len(rows),len(order),dict(status),"requests",cost["api"],"peak CNY",round(cost["upper"]/1e8,5),file=sys.stderr,flush=True)
        finally:await pool.stop()
    check(list(rows)==order and cost["api"]>=len(order) and (services,t)==tools(),"incomplete run")
    planner=dict(goal_calls=len(rows),candidate_calls=cost["api"]-len(rows),cache_hits=0,restored=cost["restored"])
    save(root/"live.json",dict(order=order,receipts=receipts,elapsed=time.monotonic()-start,planner=planner))
    records={}
    for k,r in rows.items():
        p=root/"records"/(k+".json");save(p,r);records[k]=sha(p)
    return close_run(receipt,root,records,dict(mode="deepseek",fixed=False,status=dict(status),controls={},
        planner=planner,live_sha256=sha(root/"live.json"),seconds=time.monotonic()-start,prompts=evidence,
        billing=dict(cost),history=cfg["history"],guide=digest(GUIDE) if history else None))
def build(info):
    server=FastMCP("rs_cross_scene_workbench")
    gate=asyncio.Lock()
    @server.tool()
    async def run_monitoring_panel(batch:str,experiment:str)->dict:
        """Run one named public panel. Remote planning, all files and detectors stay on this Mac."""
        async with gate:
            check(experiment in info["monitoring"],"unsupported command")
            return await run(experiment,batch,info["monitoring"][experiment])
    return server
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--sha256",required=True)
    release=load(pinned(BASE/"release.json",parser.parse_args().sha256))
    pinned(D/"paired/release.json",release["previous"])
    for p,h in release["files"].items():pinned(Path(p),h)
    build(release).run(transport="stdio")
