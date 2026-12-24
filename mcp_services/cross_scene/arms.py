"""Audited RGB256 arms. No target loader in this module, no opaque prediction cache."""
from .pipeline import check,plain,sha,pinned,load,save,D,S,MAC,ROOT,SceneTransport,verify_service_pins,inspect_inputs,MaskScope,review_mask,measure_mask
from .router import LE,WH,SN,describe,choose
from agent_framework.scene_detector import _receipt_path,_payload
from pathlib import Path
from PIL import Image
import numpy as np
import asyncio,copy,json,time,hashlib,contextlib,re
NAMES={LE:"tinycd",WH:"tinycd_whu",SN:"snunet"}
CHECKPOINTS={
 LE:("RS-Weight/tinycd/levir_best.pth","743645b87199c96bd0c3271ae5df6f0918b3f1d84618dfb9396843ca08ee4a3e"),
 WH:("RS-Weight/tinycd_whu/whu_best.pth","13759cd8ccaa1397ad086a848f6d306ccc51df1ae468aecdfc2a7722fc5a8fb4"),
 SN:("algorithms/snunet/checkpoints/snunet_levir_c16.pth","314d74b0b16261e6d0917b995673de660c7b13e02e475aeec019dca9e98ef671")}
def native():
    services=load(ROOT/"workbench/deployment.json")["services"]
    review=services["scene_review"]
    check(set(review["tools"])=={"rs_inspect_pair_grid","rs_check_image_quality","rs_review_change_mask","rs_summarize_change_statistics"},"scene support contract")
    verify_service_pins(review)
    # GPU is not required. Use three independent, original MCP server entry points on this branch.
    for tool,name in NAMES.items():
        path,pin=CHECKPOINTS[tool]
        weight=pinned(MAC/path,pin)
        srv=copy.deepcopy(services["tinycd"])
        script=S/f"mcp_services/{name}/server.py"
        srv["args"][-1]=str(script);srv["cwd"]=str(script.parent)
        srv["command"]=load(D/"discovery/services.json")[name]["command"]
        srv.update(command_sha256=sha(srv["command"]),entry_sha256=sha(script),tools=[tool])
        srv['env'].update(RS_WEIGHT_PATH=str(weight),RS_NUM_THREADS="3")
        verify_service_pins(srv);services[name]=srv
    return services
def qsha(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()
def image(key,role,hashes):
    check(re.fullmatch("K[0-9a-f]{12}",key) and role in ("before","after"),"unknown image")
    return pinned(D/"pool"/key/(role+".png"),hashes[role])
def result_mask(path):
    with Image.open(path) as f:
        a=np.asarray(f)
        check(f.mode=="L" and a.shape==(256,256) and np.isin(a,[0,1]).all(),"binary output grid")
        return a
async def predict(invoke,tool,paths,root):
    root.mkdir()
    args=dict(image_before=str(paths[0]),image_after=str(paths[1]),output_dir=str(root))
    started=time.perf_counter()
    reply=await invoke(NAMES[tool],tool,args)
    wall=time.perf_counter()-started
    if reply.get("isError"):raise ValueError(str(reply.get("content",""))[:350])
    result=_payload(reply)
    mask,n=_receipt_path(result,tinycd=True,arguments=args,checkpoint_sha256=CHECKPOINTS[tool][1])
    check(mask.is_relative_to(root) and mask.name and mask.suffix==".png","model output location")
    a=result_mask(mask)
    check(n==int(a.sum()),"raw mask count mismatch")
    report=Path(next(x['path'] for x in result["artifacts"] if x["kind"]=="run_record")).resolve(strict=True)
    check(report.is_relative_to(root) and load(report)==result,"detector receipt not persisted")
    return dict(tool=tool,mask=str(mask),sha256=sha(mask),record=str(report),record_sha256=sha(report),
                reported=n,pixel_hash=hashlib.sha256(a.tobytes()).hexdigest(),seconds=wall,
                cold=bool(result["diagnostics"].get("model_loaded_this_call")))
def inspect_row(row):
    check(set(row)=={"id","hashes"} and set(row["hashes"])=={"before","after"},"unexpected arm metadata")
    return [image(row["id"],k,row["hashes"]) for k in ("before","after")]
async def validate_one(invoke,item,root):
    start=time.perf_counter()
    key=item["id"];paths=inspect_row(item)
    folder=root/key;folder.mkdir()
    fv=describe(*paths)
    outputs={}
    order=sorted(NAMES,key=lambda x:qsha([key,x]))
    for tool in order:outputs[tool]=await predict(invoke,tool,paths,folder/NAMES[tool])
    check(paths==inspect_row(item),"validation input lost")
    return dict(id=key,features=fv,arms=outputs,order=order,total=time.perf_counter()-start)
async def test_one(invoke,item,root,policy,locked):
    start=time.perf_counter()
    key=item["id"];paths=inspect_row(item)
    folder=root/key;folder.mkdir()
    work=folder/"inspection";work.mkdir()
    vetted=await inspect_inputs(invoke,before=paths[0],after=paths[1],target=(0,0,256,256),work=work)
    check(vetted.get("support") and vetted["valid_pixels"]==65536,"invalid benchmark pixel grid")
    for checked,p in zip((vetted["before"],vetted["after"]),paths):
        with Image.open(checked) as f,Image.open(p) as g:check(np.array_equal(np.asarray(f),np.asarray(g)),"RGB drift")
    model_start=time.perf_counter()
    choice=choose(policy,describe(*paths),list(NAMES))
    cost=time.perf_counter()-model_start
    check(choice==locked[key]["primary"],"live route does not match precommitted decision")
    order=sorted([*NAMES,"agent"],key=lambda x:qsha([key,x]))
    actual=choice["tool"]
    save(folder/"choice.json",dict(choice=choice,locked=qsha(locked[key]),order=order))
    outputs={}
    for arm in order:
        tool=actual if arm=="agent" else arm
        result=await predict(invoke,tool,paths,folder/("agent" if arm=="agent" else NAMES[tool]))
        outputs[arm]=result
    check(outputs["agent"]["pixel_hash"]==outputs[actual]["pixel_hash"],"independent inference not reproducible")
    p=Path(outputs["agent"]["mask"]);support=vetted["support"]
    scope=MaskScope(key,folder.parent.parent.name,sha(work/"target_binding.json"),sha(p),sha(support))
    work=folder/"review";work.mkdir()
    review=await review_mask(invoke,mask=p,support=support,scope=scope,work=work)
    check(review["scope"]==scope and review["accepted"],"insufficient review evidence")
    work=folder/"statistics";work.mkdir()
    stat=await measure_mask(invoke,mask=p,support=support,scope=scope,work=work)
    check(stat["scope"]==scope and stat["changed_pixels"]==outputs["agent"]["reported"] and stat["valid_pixels"]==65536,"statistics mismatch")
    check(paths==inspect_row(item),"test input lost")
    return dict(id=key,arms=outputs,inspection=plain(vetted),geometry_verified=False,order=order,choice=choice,
               choice_seconds=cost,review=plain(review),statistics=plain(stat),
               ready=vetted["quality_usable"] and stat["changed_pixels"] not in (0,65536),total=time.perf_counter()-start)

class Experiment:
    def __init__(self,name,batch,seal):
        check(re.fullmatch("[a-z][a-z0-9_]{0,27}",name) and re.fullmatch("[0-9a-f]{16}",batch),"invalid run")
        self.spec=load(pinned(D/"protocol"/(name+".arm.json"),seal))
        self.phase=self.spec["phase"]
        check(self.phase in ("validation","test"),"unknown study phase")
        self.items=self.spec["items"]
        self.services=native()
        check(qsha(self.services)==self.spec["services"],"deployment drift")
        for k,h in self.spec["code"].items():pinned(Path(k),h)
        self.dest=D/"studies"/batch
        self.dest.mkdir(parents=True,exist_ok=False)
        self.meta=dict(phase=self.phase,batch=batch,name=name,seal=seal,count=len(self.items))
        save(self.dest/"session.json",self.meta)
        if self.phase=="test":
            self.policy=load(pinned(D/"reference/main.json",self.spec["memory"]))
            self.locked=load(pinned(D/"reference/choices.json",self.spec["locked"]))
            check(len(self.locked)==len(self.items),"incomplete plan")
        self.results=self.dest/"records";self.results.mkdir()
        self.mcp=self.dest/"mcp";self.mcp.mkdir()
        self.rows={}
    async def run(self):
        async with SceneTransport(self.services,work=self.mcp,timeout=300) as invoke:
            self.root=self.mcp/"job";self.root.mkdir()
            for i,item in enumerate(self.items):
                k=item["id"]
                if self.phase=="validation":row=await validate_one(invoke,item,self.root)
                else:row=await test_one(invoke,item,self.root,self.policy,self.locked)
                path=self.results/(k+".json")
                save(path,row)
                self.rows[k]=sha(path)
                if not i or (i+1)%20==0:
                    save(self.dest/"progress.json",dict(completed=i+1,of=len(self.items)))
                    print(self.phase,i+1,len(self.items),file=__import__("sys").stderr,flush=True)
        check(self.services==native() and len(self.rows)==len(self.items),"run signature mismatch")
        save(self.dest/"closed.json",dict(**self.meta,receipts=self.rows))
        return {**self.meta,"sha256":sha(self.dest/"closed.json")}
