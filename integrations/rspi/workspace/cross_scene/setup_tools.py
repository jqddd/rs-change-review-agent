"""Resolve Mac interpreters for the unmodified detector services on the RSPi project."""
import sys,json,os,hashlib,concurrent.futures
from pathlib import Path
D=Path(__file__).resolve().parent
ROOT=D.parent;S=ROOT/"source";MAC=ROOT.parents[1]/"Change-Agent-Mac"
V=MAC/"work/mac-arm64/envs"
sys.path.insert(0,str(S))
from agent_framework.mcp_bridge import MCPBridge,load_services
def sha(f):
    with Path(f).open('rb') as data:return hashlib.file_digest(data,"sha256").hexdigest()
def save(f,x):
    f.parent.mkdir(parents=True,exist_ok=True)
    tmp=f.with_name(f.name+".new")
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n")
    tmp.replace(f)
def load(f):return json.loads(Path(f).read_text())
def services():
    config=load_services(MAC/"work/mac-arm64/services.json")
    orig=config.pop("scene_review")
    info=config["domain_review"]
    info.update(args=["-B","-u",str(S/"mcp_services/cross_scene/selector.py")],cwd=str(S),expected_tools=2)
    for n in ["irg_mcs","m3c2"]:
        config[n]=dict(command=str(V/n/"bin/python"),cwd=str(S),result_contract="rs_inference",expected_tools=1,
                      args=["-B","-u",str(S/f"mcp_services/{n}/server.py")],env={"PYTHONDONTWRITEBYTECODE":"1"})
    # The upstream default is a Windows relative path on POSIX. Probe only existing native paths.
    import shutil
    matlab=shutil.which("matlab") or next((str(p) for p in sorted(Path("/Applications").glob("MATLAB*/bin/matlab")) if p.is_file()),"/Applications/MATLAB.app/bin/matlab")
    config["irg_mcs"]["env"]["RS_MATLAB_BIN"]=matlab
    config["irg_mcs"]["env"]["RS_IRG_GRAPHCUT_DIR"]=str(MAC/"work/t13-implementation/GC/GC")
    for label,spec in config.items():
        spec["env"].update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",RS_DEVICE="cpu",PYTHONNOUSERSITE="1")
        for p in (spec["command"],spec["args"][-1]):
            if not Path(p).is_file():raise ValueError("missing "+str(p))
    return config

def discover():
    cfg=services()
    loc=D/"discovery"
    def task(name):
        b=MCPBridge({name:cfg[name]},loc/"logs"/name,device="cpu",quiet=True)
        b.discover()
        print(name,len(b.tools),str(b.discovery_errors)[:210],flush=True)
        return name,b.tools,b.discovery_errors
    tools={};errors={}
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for name,result,err in pool.map(task,sorted(cfg)):
            if tools.keys()&result.keys():raise ValueError("duplicate")
            tools.update(result);errors.update(err)
    blocked={}
    for tool,entry in tools.items():
        for p in entry.get("capabilities",[]):
            runtime=p.get("runtime",{})
            if isinstance(runtime,dict) and runtime.get("available") is False:
                blocked[tool]=runtime.get("missing",[]) or ["native_runtime_unavailable"]
            if p.get("available_for_inference") is False:
                blocked[tool]=[p.get("operational_status","unavailable")]
    save(loc/"tools.json",tools)
    save(loc/"services.json",cfg)
    pins={s:dict(command=sha(c["command"]),entry=sha(c["args"][-1])) for s,c in cfg.items()}
    index=dict(source="feat/scene-c-rspi@abe86ee",services=len(cfg),count=len(tools),errors=errors,
          tools=sha(loc/"tools.json"),config=sha(loc/"services.json"),blocked=blocked,pins=pins,
          task_source=sha(S/"agent_framework/vision_scene.py"),adaptive=sha(S/"agent_framework/adaptive.py"),
          implementation=sha(S/"agent_framework/tool_selection.py"))
    save(loc/"audit.json",index)
    print("tools",len(tools),"blocked",blocked,"errors",errors,flush=True)
    if errors:raise RuntimeError("Incomplete discovery")
if __name__=="__main__":discover()
