"""From a batch question to the original Scene C budgeted review, through live MCP only."""
from .live_bridge import *
from .arms import NAMES,native,inspect_row,LE,WH,SN,CHECKPOINTS,result_mask,predict,qsha
from .router import describe,choose as choose_visual
from agent_framework.scene_detector import _receipt_path
from mcp_services.scene_c.study import probability
from mcp_services.scene_c.review_policy import choose,features
import copy
PROFILE="rs_analyze_image_pair"
def monitored():
    services=native()
    for tool,alias in NAMES.items():
        cfg=services[alias]
        if tool==WH:
            script=Path(__file__).with_name("observe_whu.py")
            cfg["args"][-1]=str(script)
        else:
            script=S/"mcp_services/scene_c/study_detector.py"
            cfg["args"][-1:]=["-X","study_detector="+alias,str(script)]
        cfg["entry_sha256"]=sha(script)
        verify_service_pins(cfg)
    return services

def read_score(raw,kind):
    p=probability(raw.with_name("probability.npy"))
    mask=result_mask(raw)
    diff=(p>.5)!=mask
    check(not diff.any() or kind==SN and not np.any(diff&(np.abs(p-.5)>1.e-6)),"binary and soft predictions differ")
    return p
def observed(meta):
    mask=pinned(Path(meta["mask"]),meta["sha256"])
    p=read_score(mask,meta["tool"])
    return dict(**meta,probability=sha(mask.with_name("probability.npy"))),p
def first_arm(pool,folder,question,paths,cache,policy,expected):
    inputs=dict(before=str(paths[0]),after=str(paths[1]))
    llm=Planner(cache,policy,inputs)
    bridge=pool.bridge(folder)
    trace=run_adaptive(bridge,llm,question,**inputs,confirm_alignment=True)
    save(folder/"planner.json",llm.calls)
    check(trace["status"] in ("needs_review","completed") and len(trace["deliveries"])==1,
          "primary selection failed "+str(trace.get("reason")))
    check(trace["intent"]["task"]=="T01" and trace["intent"]["operation"]=="detect" and trace["intent"]["requirement"]=="standard","goal mismatch")
    check(not trace.get("fallbacks") and set(trace["prechecks"][0]["candidates"])==set(NAMES),"candidate list mismatch")
    choice=trace["decisions"][0];tool=choice["tool"]
    check(choice==expected and tool in (LE,WH),"committed visual choice changed")
    check([r["tool"] for r in bridge.invocations]==[SELECT,PROFILE,tool] and all(r["ok"] for r in bridge.invocations),"wrong live stages")
    record=bridge.invocations[-1];res=record["result"]
    mask,n=_receipt_path(res,tinycd=True,arguments=record["arguments"],checkpoint_sha256=CHECKPOINTS[tool][1])
    check(mask.is_relative_to(folder) and int(result_mask(mask).sum())==n,"live first arm mismatch")
    run=Path(trace["deliveries"][0]["artifacts"]["run_record"])
    check(load(run)==res,"primary receipt drift")
    raw=dict(tool=tool,mask=str(mask),sha256=sha(mask),record=str(run),record_sha256=sha(run),reported=n,
             seconds=record["elapsed_seconds"])
    info,p=observed(raw)
    return (dict(choice=choice,first=info,first_status=trace["status"],
           stages=trace["stages"],intent=trace["intent"],invocations=sha(folder/"invocations.json"),
           trace=sha(folder/"adaptive_result.json"),planner=sha(folder/"planner.json")),p)

def schedule(probs,keys,method="uncertain"):
    check(len(keys)==16 and len(set(keys))==16,"batch size")
    valid=np.array([k in probs for k in keys],bool).reshape(1,16)
    x=np.stack([features(probs[k]) if k in probs else np.zeros(5) for k in keys]).reshape(1,16,5)
    if method=="position":return [k for k in keys if k in probs][:2]
    mask=choose(x,valid,keys,method,2).reshape(-1)
    return [k for i,k in enumerate(keys) if mask[i]]
def combined(p,q):
    # Same arithmetic and strict threshold as StudySession.finish_mean.
    return ((p+q)>1.0).astype(np.uint8)
async def finish(invoke,folder,batch,row,base,extra):
    key=row["id"]
    info=row["inspection"]
    mask=pinned(Path(row["first"]["mask"]),row["first"]["sha256"])
    if extra is not None:
        mask=folder/"consensus.png"
        Image.fromarray(combined(base,extra)).save(mask)
    support=Path(info["support"])
    binding=folder/"inspect/target_binding.json"
    scope=MaskScope(key,batch,sha(binding),sha(mask),sha(support))
    w=folder/"review";w.mkdir()
    review=await review_mask(invoke,mask=mask,support=support,scope=scope,work=w)
    check(review["scope"]==scope and review["accepted"],"mask review incomplete")
    w=folder/"measurement";w.mkdir()
    stat=await measure_mask(invoke,mask=mask,support=support,scope=scope,work=w,questions={"building":["pixels","regions"]})
    check(stat["scope"]==scope and stat["valid_pixels"]==65536 and stat["changed_pixels"]==int(result_mask(mask).sum()),"wrong final statistics")
    row.update(review=plain(review),statistics=plain(stat),final=str(mask),final_sha256=sha(mask),
           status="needs_review" if stat["changed_pixels"] in (0,65536) else "completed")
async def block(invoke,pool,root,batch,items,options,cache,policy,locked,offset):
    work=root/"mcp/job"
    keys=[v["id"] for v in items];rows={};bases={};inputs={};second={}
    for obj in items:
        k=obj["id"];folder=work/k;folder.mkdir()
        paths=inspect_row(obj);inputs[k]=paths
        w=folder/"inspect";w.mkdir()
        info=await inspect_inputs(invoke,before=paths[0],after=paths[1],target=(0,0,256,256),work=w)
        row=rows[k]=dict(id=k,group=offset,geometry_verified=False,inspection=plain(info))
        if not info["quality_usable"]:
            row.update(status="input_needs_review")
            continue
        check(info["support"] and info["valid_pixels"]==65536,"incomplete input")
        for p,a in zip(paths,[info["before"],info["after"]]):
            with Image.open(p) as src,Image.open(a) as dst:
                check(np.array_equal(np.asarray(src),np.asarray(dst)),"unregistered pixel transform")
        data,bases[k]=await asyncio.to_thread(first_arm,pool,folder/"primary",options["question"],paths,cache,policy,locked[k]["primary"])
        row.update(data)
        check(paths==inspect_row(obj),"input drift")
    chosen=schedule(bases,keys)
    commit=dict(order=keys,method="uncertain",budget=2,chosen=chosen,
          features={k:features(v).tolist() for k,v in bases.items()},
          soft={k:rows[k]["first"]["probability"] for k in bases})
    decision=root/"decisions"/f"{offset:04d}.json";save(decision,commit)
    for k in chosen:
        v=await predict(invoke,SN,inputs[k],work/k/"secondary")
        rows[k]["second"],second[k]=observed(v)
    for k,p in bases.items():
        row=rows[k];row["decision_sha256"]=sha(decision)
        await finish(invoke,work/k,batch,row,p,second.get(k))
    # Commit live delivery before generating any additional fixed/comparison outputs.
    save(root/"delivered"/f"{offset:04d}.json",rows)
    if options.get("controls"):
        le={};wh={}
        for k,p in bases.items():
            row=rows[k];kind=row["first"]["tool"];other=WH if kind==LE else LE
            extra=await predict(invoke,other,inputs[k],work/k/"control")
            row["control"],p2=observed(extra)
            le[k],wh[k]=(p,p2) if kind==LE else (p2,p)
        replay=dict(le=schedule(le,keys),wh=schedule(wh,keys),position=schedule(bases,keys,"position"))
        save(root/"controls"/f"{offset:04d}.json",replay)
        for k in sorted(set().union(*replay.values())-set(chosen)):
            v=await predict(invoke,SN,inputs[k],work/k/"secondary_control")
            rows[k]["second_control"],second[k]=observed(v)
    for item in items:
        check(inputs[item["id"]]==inspect_row(item),"input changed after inference")
    return rows
async def run(name,batch,seal):
    cfg,root,receipt=root_for(name,batch,seal,"chains")
    check(cfg["type"]=="chain" and cfg["mode"] in ("local","rules"),"not a valid chain")
    services=monitored();check(qsha(services)==cfg["services"],"deployment changed")
    policy=load(pinned(D/"reference/main.json",cfg["memory"]))
    locked=load(pinned(D/"reference/choices.json",cfg["choices"]))
    items=load(pinned(D/"protocol/cross.testinputs.json",cfg["inputs"]))["items"][:cfg["count"]]
    check(len(items)==cfg["count"] and len(items)%16==0,"incomplete batch")
    srvs,alltools=tools()
    allowed={k:alltools[k] for k in [SELECT,PROFILE,*NAMES]}
    folder=root/"mcp";folder.mkdir()
    language=await asyncio.to_thread(Language,root) if cfg["mode"]=="local" else None
    cache=Repeated(language) if language else None
    records={};start=time.monotonic()
    try:
        async with SceneTransport(services,work=folder,timeout=300) as invoke:
            (folder/"job").mkdir()
            pool=Pool(root,srvs,allowed,{t:(invoke,alias) for t,alias in NAMES.items()})
            try:
                for i in range(0,len(items),16):
                    data=await block(invoke,pool,root,batch,items[i:i+16],cfg,cache,policy,locked,i//16)
                    for k,r in data.items():
                        p=root/"records"/(k+".json");save(p,r);records[k]=sha(p)
                    save(root/"progress.json",dict(done=len(records),of=len(items)))
                    print("live chain",len(records),len(items),file=sys.stderr,flush=True)
            finally:await pool.stop()
    finally:
        if language:await asyncio.to_thread(language.close)
    check(services==monitored() and len(records)==len(items),"chain closure drift")
    return close_run(receipt,root,records,dict(mode=cfg["mode"],controls=cfg["controls"],seconds=time.monotonic()-start,
                     planner=cache.record() if cache else None))
