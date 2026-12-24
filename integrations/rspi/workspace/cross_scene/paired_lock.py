"""Append four named, immutable supplementary jobs without altering either earlier release."""
from setup_tools import D,S,ROOT,sha,load,save
from mcp_services.cross_scene.paired import ARMS
from mcp_services.cross_scene.tasks import check,pinned,mixed_key
from datetime import datetime,timezone
from pathlib import Path
import hashlib
P=D/"paired"
C=D/"confirmation"
PARENT="d2f9b77de285866a3d7a72c42d10dce7fe412f7b68663fbcd57cda672d88d281"
def exact(file,obj):
    if not file.exists():save(file,obj)
    check(load(file)==obj,"record differs "+file.name)
def freeze():
    source=load(pinned(C/"analysis-lock.json",PARENT))
    main=load(pinned(C/"release.json",source["release"]))
    for p,h in source["files"].items():pinned(D/p,h)
    files=main["files"].copy()
    for k,h in files.items():pinned(Path(k),h)
    new=["paired_publish.py","paired_score.py","paired_math.py","paired_driver.mjs","paired_host.mjs","paired_web.mjs",
         "paired_lock.py","test_paired.py","protocol/PAIRED.md","confirmation/analysis-lock.json","confirmation/release.json",
         "confirm_math.py","confirm_reader.py","confirm_eval.py","confirm_lock.py","contribution.py","protocol/ATTRIBUTION.md"]
    pins={k:sha(D/k)for k in new}
    files.update({str(D/k):h for k,h in pins.items()})
    for path in (S/"mcp_services/cross_scene/paired.py",ROOT/"workbench/agent/extensions/rs-compare.ts"):
        files[str(path)]=sha(path)
    jobs={}
    for key,variant in ARMS.items():
        use="nextmix" if key in ("joinedrule","joinedbase") else "nextagent"
        origin=load(pinned(D/f"protocol/{use}.job.json",source["jobs"][use]))
        for name,prop in [("entries","entries"),("answers","evidence_key")]:
            ref=pinned(D/f"protocol/{use}.{name}.json",origin[prop])
            copy=D/f"protocol/{key}.{name}.json"
            if not copy.exists():copy.write_bytes(ref.read_bytes())
            pinned(copy,origin[prop])
        entries=load(D/f"protocol/{key}.entries.json")
        check(sorted(entries,key=mixed_key)==origin["order"] and len(entries)==origin["count"],"queue drift")
        check(not origin["fixed"] and origin["controls_expected"]==0,"unexpected repeated control")
        cfg=dict(origin,mode="rules" if variant=="rules" else "local",variant=variant,code=files,
                 history=main["history"] if variant=="memory" else None)
        path=D/f"protocol/{key}.job.json"
        exact(path,cfg);jobs[key]=sha(path)
    descriptor=dict(monitoring=jobs,files=files,base=main["base"],previous=source["release"])
    exact(P/"release.json",descriptor)
    h=sha(P/"release.json");exact(D/"release/ledger"/(h+".json"),descriptor)
    lock=P/"lock.json"
    if not lock.exists():
        check(not any((D/f"logs/web-{name}.json").exists()for name in ARMS),"cannot lock after outcomes")
        check(not any((D/f"logs/web-{name}.json").exists()for name in ("nextbase","nextagent","nextmix")),"supplement added after results")
    point=load(lock)["utc"] if lock.exists() else datetime.now(timezone.utc).isoformat()
    exact(lock,dict(utc=point,parent=PARENT,release=h,files=pins,jobs=jobs))
    print("Frozen",point,h,sha(lock),flush=True)
    for key in jobs:print(key,jobs[key][:14])
if __name__=="__main__":freeze()
