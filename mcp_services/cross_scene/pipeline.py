"""Offline adaptive route for approved public examples in the RSPi workbench."""
import asyncio,os,sys,hashlib,time,re,json,traceback
from pathlib import Path
from dataclasses import asdict,is_dataclass
from contextlib import suppress
S=Path(__file__).resolve().parents[2]
D=S.parent/"cross_scene"
sys.path[:0]=[str(S),str(D)]
from setup_tools import sha,load,save,MAC,ROOT
from agent_framework.mcp_bridge import MCPBridge
from agent_framework.adaptive import run_adaptive,Stop,SELECT
from agent_framework.scene_transport import SceneTransport,verify_service_pins
from agent_framework.scene_probe import inspect_inputs
from agent_framework.scene_reporting import review_mask,measure_mask
from agent_framework.scene_status import MaskScope
from mcp_services.cross_scene.router import Planner, Language
from PIL import Image
import numpy as np

def check(ok,message):
    if not ok:raise ValueError(message)
def plain(x):
    if is_dataclass(x):return plain(asdict(x))
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    if isinstance(x,Path):return str(x)
    if isinstance(x,np.generic):return plain(x.item())
    return x
def safe_name(k):
    check(re.fullmatch(r"[a-z][a-z0-9_]{1,28}",k),"invalid catalog key")
    return k
def pinned(path,expected):
    check(path.is_file() and sha(path)==expected,"input drift "+path.name)
    return path
def task_catalog(name):
    d=D/"protocol"/safe_name(name)
    seal=load(d/"sealed.json")
    pinned(D/"PROTOCOL.md",seal["plan"])
    return load(pinned(d/"requests.json",seal["requests"]))
def validate(obj):
    for p,h in obj["pins"].items():
        path=Path(p).resolve(strict=True)
        check(str(path)==p and any(path.is_relative_to(d) for d in (MAC/"RS-Dataset/mcp-smoke",D/"pool",D/"data/geo",D/"native",S/"configs",MAC/"configs")),"path not approved")
        pinned(path,h)
    check(set(obj["inputs"].values())<=set(obj["pins"]),"inputs not bound")
    check(set(obj["inputs"])<={"before","after","manifest","update","state"},"unexpected input")
def tools():
    base=D/"discovery"
    audit=load(base/"audit.json")
    services=load(pinned(base/"services.json",audit["config"]))
    alltools=load(pinned(base/"tools.json",audit["tools"]))
    check(not audit["errors"] and len(services)==audit["services"] and len(alltools)==audit["count"],"incomplete discovery")
    for name,c in services.items():
        p=audit["pins"][name]
        pinned(Path(c["command"]),p["command"]);pinned(Path(c["args"][-1]),p["entry"])
    for key,n in [("implementation","tool_selection"),("adaptive","adaptive"),("task_source","vision_scene")]:
        pinned(S/f"agent_framework/{n}.py",audit[key])
    filtered={k:v for k,v in alltools.items() if k not in audit["blocked"]}
    check(not any("registration" in k or "alignment" in k for k in filtered),"no registration tool")
    return services,filtered

class Review:
    """Reuse the exact M1, M2, M6 and M7 RPC adapters of the installed native Scene C workflow."""
    def __init__(self,root):
        self.root=root/"scene";self.root.mkdir()
        self.scene=None
        self.runner=asyncio.Runner()
        self.evidence=dict(stages=[],geometry_verified=False)
    async def start(self):
        service=load(ROOT/"workbench/deployment.json")["services"]["scene_review"]
        verify_service_pins(service)
        check(set(service["tools"])=={"rs_inspect_pair_grid","rs_check_image_quality","rs_review_change_mask","rs_summarize_change_statistics"},"unexpected scene tools")
        self.scene=SceneTransport({"scene_review":service},work=self.root)
        self.call=await self.scene.__aenter__()
        self.job=self.root/"job";self.job.mkdir()
    async def invoke(self,service,tool,args):
        start=time.monotonic()
        result=await self.call(service,tool,args)
        self.evidence["stages"].append(dict(tool=tool,ok=result.get("isError") is False,seconds=time.monotonic()-start))
        return result
    async def inspect(self,before,after):
        await self.start()
        work=self.job/"inputs";work.mkdir()
        result=await inspect_inputs(self.invoke,before=before,after=after,target=(0,0,256,256),work=work)
        self.evidence["input_review"]=plain(result)
        if result["quality_usable"]:
            self.support=result["support"]
            for name,path in (("before",before),("after",after)):
                with Image.open(result[name]) as a,Image.open(path) as b:check(np.array_equal(np.array(a),np.array(b)),"input mismatch")
            self.grid=sha(work/"target_binding.json")
        return bool(result["quality_usable"])
    async def finish(self,mask,tag):
        scope=MaskScope(tag,self.root.parent.parent.name,self.grid,sha(mask),sha(self.support))
        work=self.job/"review";work.mkdir()
        reviewed=await review_mask(self.invoke,mask=mask,support=self.support,scope=scope,work=work)
        self.evidence["review"]=plain(reviewed)
        if not reviewed["accepted"] or reviewed["scope"]!=scope:return False
        work=self.job/"measurement";work.mkdir()
        measured=await measure_mask(self.invoke,mask=mask,support=self.support,scope=scope,work=work,questions={"building":["pixels","regions"]})
        check(measured["scope"]==scope and sha(mask)==scope.mask_id and sha(self.support)==scope.valid_support_id,"mask or support changed")
        with Image.open(mask) as a,Image.open(self.support) as b:
            valid=np.asarray(b)==1
            check(measured["changed_pixels"]==int(((np.asarray(a)==1)&valid).sum()) and measured["valid_pixels"]==int(valid.sum()),"incorrect statistics")
        self.evidence["measurement"]=plain(measured)
        return True
    def close(self):
        if self.scene is not None:self.runner.run(self.scene.__aexit__(None,None,None))
        self.runner.close()
        save(self.root/"evidence.json",plain(self.evidence))

class Chain(MCPBridge):
    scene=None
    def invoke(self,tool,arguments):
        rec=super().invoke(tool,arguments)
        if tool==SELECT and rec['ok'] and arguments.get('task_id')=='T01' and arguments.get('image_before') and rec["result"]["diagnostics"]["compatible_tools"]:
            before,after=(Path(arguments["image_"+role]) for role in ("before","after"))
            with Image.open(before) as im:sz=im.size
            if sz==(256,256):
                self.scene=Review(self.run_dir)
                if not self.scene.runner.run(self.scene.inspect(before,after)):raise Stop("needs_review","workbench_input_quality")
        return rec

def execute(base,key,request,service_cfg,tool_cfg,memory,language,question=None):
    start=time.monotonic()
    folder=base/key
    check(not folder.exists(),"run already exists")
    validate(request)
    bridge=Chain(service_cfg,folder,device="cpu",quiet=True)
    bridge.tools=tool_cfg
    q=question or request["question"]
    model=Planner(language,memory,request["inputs"])
    scene_status="not_applicable";fault=None
    try:
        trace=run_adaptive(bridge,model,q,**request["inputs"],confirm_alignment=request["allow_paired_estimate"])
        if bridge.scene and trace.get('deliveries') and trace.get('status') in ('completed','needs_review'):
            mask=Path(trace["deliveries"][-1]['artifacts']['mask_label'])
            scene_status="passed" if bridge.scene.runner.run(bridge.scene.finish(mask,key)) else "review_required"
            if scene_status!="passed" and trace['status']=='completed':
                trace.update(status="needs_review",reason="workbench_review_rejected")
        elif bridge.scene:scene_status="stopped_before_review"
        validate(request)
    except Exception as e:
        (folder/"exception.log").write_text(traceback.format_exc())
        trace=locals().get("trace",dict(deliveries=[],stages=[],decisions=[]))
        trace.update(status="failed",reason=type(e).__name__+" "+str(e)[:170])
        fault=True
    finally:
        if bridge.scene:bridge.scene.close()
    if "adaptive_result" not in trace and not (folder/"adaptive_result.json").is_file():
        save(folder/"interrupted.json",trace)
    save(folder/"planner.json",model.calls)
    batch=base.name
    summary=dict(key=key,batch=batch,input_hashes=request["pins"],question=q,planner="local_qwen" if language else "diagnostic_rules",
        intent=trace.get("intent"),decisions=trace.get("decisions",[]),prechecks=trace.get("prechecks",[]),
        status=trace["status"],reason=trace.get("reason",""),scene_status=scene_status,
        scene=plain(bridge.scene.evidence) if bridge.scene else None,geometry_verified=False,review_integration="Scene C RGB256 building" if bridge.scene else "native task output validation",
        verified_deliveries=trace["deliveries"],fallbacks=trace.get("fallbacks",[]),
        calls=[dict(tool=r["tool"],ok=r["ok"],seconds=r["elapsed_seconds"],error=r.get("error")) for r in bridge.invocations],
        artifacts={a["path"]:a["sha256"] for r in bridge.invocations for a in r.get("verified_artifacts",[])},
        wall_seconds=time.monotonic()-start,exception=bool(fault))
    for path,h in summary["artifacts"].items():
        check(Path(path).resolve().is_relative_to(folder),"escaped output directory");pinned(Path(path),h)
    save(folder/"result.json",summary)
    return dict(batch=batch,key=key,state=summary["status"],reason=summary["reason"][:135],seconds=round(summary["wall_seconds"],2),
        task=(summary["intent"] or {}).get("task"),delivered=[v["tool"] for v in summary["verified_deliveries"]],checksum=sha(folder/"result.json"))

class Panel:
    def __init__(self,catalog,mode,memory,batch):
        if not re.fullmatch(r"[0-9a-f]{16}",batch) or mode not in ("local","rules"):raise ValueError("invalid workbench request")
        self.requests=task_catalog(catalog)
        self.base=D/"runs"/batch
        self.base.mkdir(exist_ok=False,parents=True)
        self.mode=mode
        self.services,self.tools=tools()
        self.memory=load(D/"reference"/(safe_name(memory)+".json"))
        self.spec=dict(catalog=catalog,panel_hash=sha(D/"protocol"/catalog/"sealed.json"),
            mode=mode,batch=batch,memory=memory,memory_sha256=sha(D/"reference"/(memory+".json")),
            discovery=sha(D/"discovery/audit.json"),pipeline=sha(Path(__file__)),router=sha(Path(__file__).with_name("router.py")))
        save(self.base/"run.json",self.spec)
        self.language=Language(self.base) if mode=="local" else None
    def run(self,key,text=None):
        if key not in self.requests:raise ValueError("request key not approved")
        return execute(self.base,key,self.requests[key],self.services,self.tools,self.memory,self.language,text)
    def close(self):
        if self.language:self.language.close()
