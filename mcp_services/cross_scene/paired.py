"""Isolated follow-up commands. Share the frozen adaptive interface and its detectors."""
import asyncio,argparse,json,time,sys
from pathlib import Path
from collections import Counter
from mcp.server.fastmcp import FastMCP
from .tasks import (D,Each,Language,Pool,check,close_run,load,mixed_key,pinned,plan_one,
                    root_for,save,sha,tools,validate,run as unmodified)
from .followup import GUIDE,context,digest
ROOT=D/"paired"
ARMS={"joinedbase":"original","joinedrule":"rules","guideonly":"guide","memoryonly":"memory"}
class Component:
    """Expose only the registered single component to the original language backend."""
    def __init__(self,language,variant,scores=None):
        check(variant in ("guide","memory"),"unknown component")
        check((variant=="memory")==bool(scores),"wrong historical evidence")
        self.language=language;self.variant=variant;self.scores=scores
        self.events=[]
    def chat(self,messages):
        base,query=messages
        check((base["role"],query["role"])==("system","user"),"wrong prompt")
        data=json.loads(query["content"])
        extra,kind="","unchanged"
        if "question" in data:
            if self.variant=="guide":extra,kind=GUIDE,"contract"
        elif self.variant=="memory":
            extra,kind=context(data,self.scores)
        prefix=base["content"]
        effective=prefix+extra
        raw=self.language.chat([dict(base,content=effective),query])
        self.events.append(dict(type=kind,base=digest(prefix),extra=digest(extra),effective=digest(effective),
            data=digest(json.dumps(data,ensure_ascii=False,sort_keys=True)),response=digest(raw)))
        return raw
async def component_run(name,batch,sealed):
    cfg,root,receipt=root_for(name,batch,sealed,"panels")
    arm=ARMS[name]
    check(arm==cfg["variant"] and cfg["mode"]=="local" and not cfg["fixed"],"wrong comparator")
    scores=None
    if arm=="memory":
        scores=load(pinned(D/"confirmation/history.json",cfg["history"]))["f1"]
    else:check(cfg["history"] is None,"historical evidence forbidden")
    catalog=load(pinned(D/f"protocol/{name}.entries.json",cfg["entries"]))
    order=sorted(catalog,key=mixed_key)
    check(len(order)==cfg["count"]==966 and order==cfg["order"] and cfg["reset_after"]==1024,"input changes")
    for e in catalog.values():validate(e)
    services,tools_by_id=tools()
    language=await asyncio.to_thread(Language,root)
    prompts={};rows={};status=Counter()
    try:
        model=Component(language,arm,scores)
        planner=Each(model)
        start=time.monotonic()
        work=root/"services"/"0";work.mkdir(parents=True)
        pool=Pool(work,services,tools_by_id)
        try:
            for k in order:
                begin=len(model.events)
                item=root/"live"/k
                live=await asyncio.to_thread(plan_one,pool,item,catalog[k],planner,dict(utility={}))
                events=model.events[begin:]
                check(events and events[0]["type"]==("contract" if arm=="guide" else "unchanged"),"incorrect task prompt")
                check(all(e["type"]!="contract" for e in events[1:]),"unexpected guide")
                signature=item/"prompt-evidence.json"
                save(signature,events);prompts[k]=sha(signature)
                rows[k]=dict(id=k,live=live,controls={})
                save(root/"decisions"/(k+".json"),live)
                status[live["status"]]+=1
                if len(rows)%20==0 or len(rows)==1:
                    print("routed",len(rows),len(order),dict(status),file=sys.stderr,flush=True)
        finally:await pool.stop()
        check(order==list(rows) and planner.goals==len(order),"wrong number of plans")
        save(root/"live.json",dict(order=order,receipts={k:sha(root/"decisions"/(k+".json")) for k in order},
            elapsed=time.monotonic()-start,planner=planner.record()))
    finally:await asyncio.to_thread(language.close)
    hashes={}
    for k,row in rows.items():
        record=root/"records"/(k+".json")
        save(record,row);hashes[k]=sha(record)
    check((services,tools_by_id)==tools(),"changed services")
    return close_run(receipt,root,hashes,dict(mode="local",fixed=False,status=dict(status),controls={},
        live_sha256=sha(root/"live.json"),seconds=time.monotonic()-start,planner=planner.record(),
        prompts=prompts,history=cfg["history"],guide=digest(GUIDE) if arm=="guide" else None))
def build(info):
    server=FastMCP("rs_cross_scene_workbench")
    gate=asyncio.Lock()
    @server.tool()
    async def run_monitoring_panel(batch:str,experiment:str)->dict:
        """Run a named prespecified paired comparison with the unchanged local detector stack."""
        async with gate:
            check(experiment in ARMS and experiment in info["monitoring"],"unsupported comparison")
            key=info["monitoring"][experiment]
            fn=unmodified if ARMS[experiment] in ("original","rules") else component_run
            return await fn(experiment,batch,key)
    return server
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--sha256",required=True)
    args=parser.parse_args()
    info=load(pinned(ROOT/"release.json",args.sha256))
    pinned(D/"confirmation/release.json",info["previous"])
    for path,h in info["files"].items():pinned(Path(path),h)
    build(info).run(transport="stdio")
