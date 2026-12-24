"""Bind the fourth, isolated MCP endpoint. Leave existing workbench entries unchanged."""
from setup_tools import *
import copy
from mcp_services.cross_scene.pipeline import safe_name,task_catalog,validate,tools
name=safe_name(sys.argv[1]);mem=safe_name(sys.argv[2])
requests=task_catalog(name)
for req in requests.values():validate(req)
tools()
dest=ROOT/"workbench/agent/mcp.json"
doc=load(dest)
before=copy.deepcopy(doc)
cfg=doc["mcpServers"]
if set(cfg)-{"scene_c","scene_c_batch","scene_c_study","rs_tasks"}:raise ValueError("unrelated MCP entries")
release=D/"release/workbench.json"
files=[D/"protocol"/name/"requests.json",D/"protocol"/name/"sealed.json",D/"reference"/(mem+".json"),
       ROOT/"workbench/deployment.json",D/"discovery/audit.json",D/"setup_tools.py",D/"local_model.py",D/"PROTOCOL.md",
       *(S/"mcp_services/cross_scene").glob("*.py")]
def register(key):
    safe_name(key)
    file=D/"protocol"/(key+".job.json")
    item=load(file)
    if item["type"]!="panel" or any(sha(k)!=v for k,v in item["code"].items()):raise ValueError("unapproved job "+key)
    return sha(file)
panels={k:register(k) for k in sys.argv[3:]}
if release.exists():
    save(D/"release/ledger"/(sha(release)+".json"),load(release))
save(release,dict(catalog=name,memory=mem,monitoring=panels,files={str(p):sha(p) for p in files}))
save(D/"release/ledger"/(sha(release)+".json"),load(release))
server=copy.deepcopy(cfg["scene_c"])
server.update(command=str(V/"prithvi_burn/bin/python"),cwd=str(S),args=["-B","-m","mcp_services.cross_scene.gateway","--sha256",sha(release)],timeout=1800)
server['env'].update(OPENBLAS_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONNOUSERSITE="1")
if "rs_tasks" not in cfg:save(D/"release/mcp.before.json",before)
cfg["rs_tasks"]=server
save(D/"release/endpoint.json",server)
save(dest,doc)
print(name,mem,len(requests),sha(release))
