"""Bounded label-blind workbench batches. Selection always runs on the actual input."""
from .live_bridge import *
from agent_framework.adaptive import verify
from jsonschema import Draft202012Validator
from collections import defaultdict,Counter

BIFA="rs_bifa_sysu_detect_changes"
CF="rs_changeformer_detect_mixed_changes"
DS="rs_bifa_dsifn_detect_changes"
ROAD="rs_mci_detect_roads"
TREES="rs_forestchat_detect_forest_changes"
CROP="rs_bifa_clcd_detect_changes"
SEG="rs_mambascd_detect_semantic_changes"
COMPETITORS={256:(BIFA,CF,ROAD,TREES),512:(DS,CROP,SEG)}
GENERIC=COMPETITORS[256]+COMPETITORS[512]
def mixed_key(key):
    return hashlib.sha256(("monitoring-mixed-workbench-v1/"+key).encode()).hexdigest()

class Each:
    """No conversation history, prompt memoization or dataset routing in a mixed sequence."""
    def __init__(self,language):
        self.language=language;self.goals=0;self.choices=0
    def chat(self,messages):
        body=json.loads(messages[-1]["content"])
        if set(body)=={"question","inputs"}:
            self.goals+=1
            check(set(body["inputs"])<={"provided","analysis_manifest","update_manifest"},"unapproved planning data")
        else:self.choices+=1
        return self.language.chat(messages)
    def record(self):return dict(goal_calls=self.goals,candidate_calls=self.choices,cache_hits=0)

def plan_one(pool,folder,entry,cache,library):
    validate(entry)
    bridge=pool.bridge(folder)
    llm=Planner(cache,library,entry["inputs"])
    trace=run_adaptive(bridge,llm,entry["question"],**entry["inputs"],confirm_alignment=True)
    save(folder/"planner.json",llm.calls)
    validate(entry)
    if not (folder/"invocations.json").is_file():save(folder/"invocations.json",[])
    return dict(status=trace["status"],reason=trace.get("reason"),intent=trace.get("intent"),decisions=trace.get("decisions",[]),
         precheck=[a["candidates"] for a in trace.get("prechecks",[])],calls=trace["stages"],
         deliveries=trace["deliveries"],artifacts={v["path"]:v["sha256"] for call in bridge.invocations for v in call.get("verified_artifacts",[])},
         files={name:sha(folder/name) for name in ("adaptive_result.json","invocations.json","planner.json")})
def control(pool,folder,entry,tool):
    validate(entry);check(tool in GENERIC,"unapproved fixed control")
    bridge=pool.bridge(folder)
    check(set(entry["inputs"])=={"before","after"},"not a binary RGB comparison")
    params={("image_"+k):p for k,p in entry["inputs"].items()}
    params.update(output_dir=str(folder/"artifacts"))
    Draft202012Validator(bridge.tools[tool]["input_schema"]).validate(params)
    call=bridge.invoke(tool,params)
    response=dict(tool=tool,ok=call['ok'],seconds=call['elapsed_seconds'],error=call.get("error"),receipt=sha(folder/"invocations.json"))
    if call["ok"]:
        task={ROAD:"T02",TREES:"T05",CROP:"T06",SEG:"T04"}.get(tool,"T03")
        outputs=verify(call,dict(task=task,requirement="standard"),tool)
        response.update(outputs=outputs,artifacts={v["path"]:v["sha256"] for v in call["verified_artifacts"]})
    validate(entry)
    return response
async def run(name,batch,seal):
    cfg,root,receipt=root_for(name,batch,seal,"panels")
    check(cfg["type"]=="panel" and cfg["mode"] in ("rules","local"),"not a panel")
    catalog=load(pinned(D/"protocol"/(name+".entries.json"),cfg["entries"]))
    check(len(catalog)==cfg["count"] and all(re.fullmatch("K[0-9a-f]{12}",k) for k in catalog),"entry mismatch")
    services,alltools=tools()
    library=dict(utility={})  # Building-only experience is not loaded in the monitoring panel.
    language=await asyncio.to_thread(Language,root) if cfg["mode"]=="local" else None
    cache=Each(language) if language else None
    order=sorted(catalog,key=mixed_key)
    check(order==cfg["order"],"mixed order drift")
    start=time.monotonic()
    status=Counter();rows={}
    try:
        # Finish the live decisions and deliveries before running any fixed comparator.
        for k,entry in catalog.items():
            validate(entry)
            check(set(entry["controls"])<=set(GENERIC),"unapproved control")
        # Every query is processed in the independently sealed shuffle. Only resets at a
        # fixed interval are allowed, never based on the previous task or its outcome.
        interval=cfg["reset_after"]
        check(interval in (64,128,1024),"invalid process interval")
        for i in range(0,len(order),interval):
            group=order[i:i+interval]
            work=root/"services"/str(i);work.mkdir(parents=True)
            pool=Pool(work,services,alltools)
            try:
                for k in group:
                    row=await asyncio.to_thread(plan_one,pool,root/"live"/k,catalog[k],cache,library)
                    rows[k]=dict(id=k,live=row,controls={})
                    status[row["status"]]+=1
                    save(root/"decisions"/(k+".json"),row)
                    if len(rows)%20==0 or len(rows)==1:
                        print("routed",len(rows),len(catalog),dict(status),file=sys.stderr,flush=True)
            finally:await pool.stop()
        check(list(rows)==order and (not cache or cache.goals==len(rows)),"missing independent task plans")
        save(root/"live.json",dict(order=list(rows),receipts={k:sha(root/"decisions"/(k+".json")) for k in rows},
              elapsed=time.monotonic()-start,planner=cache.record() if cache else None))
        if language:
            await asyncio.to_thread(language.close)
            language=None
        totals=Counter()
        for tool in (GENERIC if cfg.get("fixed",True) else ()):
            selected=[k for k in rows if tool in catalog[k]["controls"]]
            if not selected:continue
            work=root/"services"/tool;work.mkdir(parents=True)
            pool=Pool(work,services,alltools)
            try:
                for j,k in enumerate(selected,1):
                    row=await asyncio.to_thread(control,pool,root/"fixed"/tool/k,catalog[k],tool)
                    rows[k]["controls"][tool]=row
                    totals["ok" if row["ok"] else "failed"]+=1
                    if j%50==0 or j==len(selected):print("control",tool,j,len(selected),dict(totals),file=sys.stderr,flush=True)
            finally:await pool.stop()
    finally:
        if language:await asyncio.to_thread(language.close)
    records={}
    for k,r in rows.items():
        path=root/"records"/(k+".json");save(path,r);records[k]=sha(path)
    check(len(records)==len(catalog) and (services,alltools)==tools(),"incomplete panel")
    return close_run(receipt,root,records,dict(mode=cfg["mode"],fixed=cfg.get("fixed",True),status=dict(status),controls=dict(totals),seconds=time.monotonic()-start,
                  live_sha256=sha(root/"live.json"),planner=cache.record() if cache else None))
