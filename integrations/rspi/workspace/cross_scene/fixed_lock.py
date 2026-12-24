"""Lock the proposed TinyCD supplement without affecting prior workbench commands."""
from setup_tools import D,ROOT,S,MAC,load,sha,save
from mcp_services.cross_scene.fixed_building import P,NAME,WEIGHT,HASH,catalogue,inputs,pinned,check
from paired_lock import exact
from fixed_score import ORIGINAL,FRESH
from datetime import datetime,timezone
from collections import Counter
from pathlib import Path
PARENT="7950e939ef0871eda6a6ff94b9d98388cfeedef4f9c4625bf5d8394e1a031c22"
def freeze():
    old=load(pinned(D/"paired/lock.json",PARENT))
    prev=load(pinned(D/"paired/release.json",old["release"]))
    files=prev["files"].copy()
    for path,h in files.items():pinned(Path(path),h)
    pinned(MAC/WEIGHT,HASH)
    added=["fixed_lock.py","fixed_score.py","fixed_publish.py","fixed_math.py","test_fixed.py","fixed_driver.mjs",
      "fixed_host.mjs","fixed_web.mjs","protocol/BUILDING_FIXED.md","paired/lock.json","paired/release.json"]
    inside={k:sha(D/k)for k in added}
    files.update({str(D/k):h for k,h in inside.items()})
    live=[S/"mcp_services/cross_scene/fixed_building.py",ROOT/"workbench/agent/extensions/rs-fixed.ts",
         S/"mcp_services/cross_scene/arms.py",S/"algorithms/pair_grid/pair_grid.py",S/"algorithms/pair_grid/handoff.py",
         MAC/"algorithms/pair_grid/handoff.py",MAC/"mcp_services/tinycd/backend.py",MAC/"mcp_services/tinycd/server.py"]
    for p in live:files[str(p)]=sha(p)
    references=[ORIGINAL/"counts.csv",ORIGINAL/"decisions.csv",ORIGINAL/"worst_bound_counts.csv",FRESH/"counts.csv",
       FRESH/"requests.csv",FRESH/"results.json",FRESH/"evidence.json"]
    refs={str(f.relative_to(D)):sha(f) for f in references}
    cfg=dict(code=files,weight=HASH,type="single",count=1559,mode="single",order={},entries={},answers={},
        sizes={"mixedlocal_256":405,"mixedlocal_512":188,"nextagent_256":646,"nextagent_512":320},
        windows={"mixedlocal":1157,"nextagent":1926})
    for key in ("mixedlocal","nextagent"):
        ref=load(D/f"protocol/{key}.job.json")
        cfg["order"][key]=ref["order"]
        cfg["entries"][key]=ref["entries"]
        cfg["answers"][key]=ref["evidence_key"]
    items=catalogue(cfg)
    tally=Counter()
    for arm,e in items.values():tally[arm+"_"+str(inputs(e)[2])]+=1
    check(tally==cfg["sizes"],"wrong dimension")
    job=D/f"protocol/{NAME}.job.json"
    exact(job,cfg)
    obj=dict(monitoring={NAME:sha(job)},files=files,base=prev["base"],previous=old["release"])
    exact(P/"release.json",obj)
    h=sha(P/"release.json");exact(D/"release/ledger"/(h+".json"),obj)
    lock=P/"lock.json"
    if not lock.exists():check(not (D/"logs/web-tinyfixed.json").exists(),"already run")
    utc=load(lock)["utc"] if lock.exists()else datetime.now(timezone.utc).isoformat()
    exact(lock,dict(utc=utc,parent=PARENT,release=h,jobs=obj["monitoring"],files=inside,references=refs))
    print(utc,h,sha(lock),dict(tally))
if __name__=="__main__":freeze()
