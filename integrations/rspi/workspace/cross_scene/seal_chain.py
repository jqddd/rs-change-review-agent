"""Pin the approved batch goal and the independent workbench services."""
from setup_tools import *
from catalog import QUESTION
from mcp_services.cross_scene.chain import monitored,qsha
from mcp_services.cross_scene.pipeline import check,safe_name
def common():
    files=[D/"protocol/CHAIN.md",D/"PROTOCOL.md",D/"local_model.py",
       D/"discovery/audit.json",ROOT/"workbench/deployment.json",
       S/"agent_framework/adaptive.py",S/"agent_framework/mcp_bridge.py"]
    return {str(p):sha(p) for p in files}
def seal(name,count,mode,controls):
    safe_name(name)
    assert count in (16,2048) and mode in ("local","rules")
    src=S/"mcp_services"
    files=[Path(__file__),*(src/"cross_scene"/n for n in ("pipeline.py","arms.py","router.py","selector.py","observe_whu.py","chain.py","live_bridge.py")),
            *(src/"scene_c"/n for n in ("study_detector.py","study.py","review_policy.py"))]
    cfg=dict(type="chain",count=count,mode=mode,controls=controls,question=QUESTION[1],
      code={**common(),**{str(p):sha(p) for p in files}},services=qsha(monitored()),
      memory=sha(D/"reference/main.json"),choices=sha(D/"reference/choices.json"),
      inputs=sha(D/"protocol/cross.testinputs.json"))
    p=D/"protocol"/(name+".job.json")
    if p.exists():check(load(p)==cfg,"name already in use")
    else:save(p,cfg)
    print(name,mode,count,controls,sha(p))
    return sha(p)
if __name__=="__main__":seal(sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4]=="controls")
