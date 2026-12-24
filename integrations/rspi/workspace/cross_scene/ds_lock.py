"""Append an isolated, text-only provider. Do not modify existing releases."""
from setup_tools import D,ROOT,S,load,sha,save
from mcp_services.cross_scene.tasks import pinned,check
from paired_lock import exact
from ds_public import PLANS
from ds_relay import inputs,BASE
from datetime import datetime,timezone
from pathlib import Path
PARENT="7950e939ef0871eda6a6ff94b9d98388cfeedef4f9c4625bf5d8394e1a031c22"
def lock():
    public=inputs()
    pin=load(pinned(D/"paired/lock.json",PARENT))["release"]
    previous=load(pinned(D/"paired/release.json",pin))
    old=load(pinned(D/"confirmation/release.json",previous["previous"]))
    files=previous["files"].copy()
    for f,h in files.items():pinned(Path(f),h)
    extra=["ds_lock.py","ds_public.py","ds_client.py","ds_relay.py","ds_web.mjs","ds_driver.mjs","ds_host.mjs","ds_audit.py","ds_publish.py",
         "protocol/DEEPSEEK.md","deepseek/public.json","paired/lock.json","paired/release.json"]
    inside={s:sha(D/s) for s in extra}
    files.update({str(D/s):h for s,h in inside.items()})
    for f in [S/"mcp_services/cross_scene/deepseek_panel.py",ROOT/"workbench/agent/extensions/rs-deepseek.ts"]:
        files[str(f)]=sha(f)
    jobs={}
    for nm,ref in PLANS.items():
        cfg=load(pinned(D/f"protocol/{ref}.job.json",old["monitoring"][ref]))
        check(len(public["goals"][nm])==cfg["count"] and not cfg["fixed"],"input drift")
        for part,prop in (("entries","entries"),("answers","evidence_key")):
            orig=pinned(D/f"protocol/{ref}.{part}.json",cfg[prop])
            target=D/f"protocol/{nm}.{part}.json"
            if not target.exists():target.write_bytes(orig.read_bytes())
            pinned(target,cfg[prop])
        assisted=nm!="dsbase"
        cfg.update(mode="deepseek",code=files,model="deepseek-flash",variant="assisted" if assisted else "original",
                   history=old["history"] if assisted else None,reset_after=1024,original=ref)
        target=D/f"protocol/{nm}.job.json"
        exact(target,cfg);jobs[nm]=sha(target)
    obj=dict(monitoring=jobs,files=files,base=previous["base"],previous=pin)
    exact(BASE/"release.json",obj)
    h=sha(BASE/"release.json")
    exact(D/"release/ledger"/(h+".json"),obj)
    p=BASE/"lock.json"
    if not p.exists():check(not list((BASE/"billing").glob("*.json")),"late change")
    utc=load(p)["utc"] if p.exists() else datetime.now(timezone.utc).isoformat()
    exact(p,dict(parent=PARENT,jobs=jobs,release=h,utc=utc,files=inside))
    print(utc,sha(p),h)
if __name__=="__main__":lock()
