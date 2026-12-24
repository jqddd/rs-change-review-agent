"""Freeze the added, distinctly named RSPi jobs without editing the first release."""
from monitor_audit import *
from mcp_services.cross_scene.followup import GUIDE,digest
from confirm_data import emit,HERE,PROMPTS,SPECS
from agent_framework.vision_scene import TASKS
import recount
from datetime import datetime,timezone

def reference():
    run=load(D/"release/mixed.json")
    check(run["batch"]=="a16768da247d3fb1","calibration origin drift")
    prev=D/"metrics/monitoring"/run["batch"]
    ids=[r["id"] for r in recount.read(prev/"decisions.csv") if r["domain"]=="land256"][:12]
    rows=recount.readcounts(prev/"counts.csv")
    totals={tool:list(recount.total(rows[k]["methods"][alias] for k in ids))
                 for tool,alias in ((BIFA,"fixed_01"),(CF,"fixed_04"))}
    check(len(set(ids))==12 and all(sum(c)==12*256*256 for c in totals.values()),"reference count")
    emitted=dict(origin=run["batch"],n=12,ids=ids,counts=totals,f1={t:round(recount.ratio_f1(z),6)for t,z in totals.items()},
      selection="first 12 256x256 general-change pairs in the original shuffled sequence",
      decisions=sha(prev/"decisions.csv"),counts_sha256=sha(prev/"counts.csv"))
    emit(HERE/"history.json",emitted)
    return emitted
def include_original():
    previous=load(D/"protocol/analysis-stage.json")
    main=load(pinned(D/"release/workbench.json","c6f0d9420a832a91e57c24eaaf0637fe919eab8f6c7de6f28bee50eb5af9fc7b"))
    check(previous["job_seals"]==main["monitoring"],"preserve first studies")
    code=main["files"].copy()
    for name,hashval in main["monitoring"].items():
        entry=load(pinned(D/f"protocol/{name}.job.json",hashval))
        for p,h in entry["code"].items():
            if p in code:check(code[p]==h,"version conflict")
            code[p]=h
    for p,h in code.items():pinned(Path(p),h)
    return code
def seal(fresh=False):
    memory=reference()
    pins=include_original()
    extra=[D/"protocol/FOLLOWUP.md",D/"protocol/READBACK.md",D/"protocol/COSTS.md",
        HERE/"history.json",D/"confirm_data.py",D/"confirm_questions.py",D/"confirm_download.py",
        D/"confirm_driver.mjs",D/"confirm_host.mjs",D/"confirm_web.mjs",D/"confirm_publish.py",D/"verify_mixed.py",
        D/"monitor_audit.py",D/"monitor_score.py",D/"recount.py",D/"pairs.py",D/"sample_data.py",Path(__file__),
        ROOT/"workbench/agent/extensions/rs-agent.ts",S/"mcp_services/cross_scene/followup.py",
        S/"scripts/prepare_clcd_cropped_pairs.py",S/"scripts/evaluate_forest_review.py"]
    for f in extra:pins[str(f)]=sha(f)
    def get(name,field):
        cfg=load(D/f"protocol/{name}.job.json")
        return load(pinned(D/f"protocol/{name}.{field}.json",cfg["entries" if field=="entries" else "evidence_key"]))
    def combine(field):
        x=get("mixedlocal",field);y=get("geoall",field)
        check(len(x|y)==1087,"duplicate")
        return x|y
    all_in=combine("entries");all_out=combine("answers")
    jobs={};guided=[]
    def job(key,variant,inputs,truth,controls=False):
        check(set(inputs)==set(truth) and len(set(inputs))==len(inputs),"held-out keys")
        for k,entry in inputs.items():
            validate(entry)
            check("target" not in entry and truth[k]["target"] not in entry["pins"],"label in inference")
        order=sorted(inputs,key=mixed_key)
        seq=[truth[k]["task"] for k in order]
        assert all(t in TASKS and t!="T01" for t in seq)
        if variant=="assisted":guided.append(key)
        files={}
        for suffix,obj in [("entries",inputs),("answers",truth)]:
            f=D/f"protocol/{key}.{suffix}.json"
            emit(f,obj)
            files[suffix]=sha(f)
        cfg=dict(type="panel",count=len(inputs),mode="rules" if variant=="rules" else "local",
            variant=variant,history=sha(HERE/"history.json") if variant=="assisted" else None,
            order=order,entries=files["entries"],evidence_key=files["answers"],fixed=controls,
            controls_expected=sum(len(r["controls"]) for r in inputs.values()) if controls else 0,
            reset_after=1024,code=pins)
        file=D/f"protocol/{key}.job.json"
        emit(file,cfg)
        jobs[key]=sha(file)
        print(key,len(order),len(set(seq)),sum(a!=b for a,b in zip(seq,seq[1:])),variant,cfg["controls_expected"],jobs[key][:10],flush=True)
    # Probe includes one earlier example per goal, outside the new sample set.
    probe={}
    for k in sorted(all_in,key=mixed_key):probe.setdefault(all_out[k]["task"],k)
    check(len(probe)==9,"nine task families")
    job("nextprobe","rules",{k:all_in[k] for k in probe.values()},{k:all_out[k] for k in probe.values()})
    job("nextmix","assisted",all_in,all_out)
    if fresh:
        f=load(HERE/"fresh.inputs.json");a=load(HERE/"fresh.labels.json")
        check(not set(f)&set(all_in) and not set(f)&set(memory["ids"]),"overlap with previous case")
        check(not {r["question"]for r in f.values()}&{r["question"] for r in all_in.values()},"phrasing overlap")
        for n in ("nextcontrol","nextbase","nextagent"):
            job(n,dict(nextcontrol="rules",nextbase="original",nextagent="assisted")[n],f,a,n=="nextcontrol")
    pub=dict(monitoring=jobs,files=pins,base=sha(D/"release/workbench.json"),assisted=guided,history=sha(HERE/"history.json"),
            guide=digest(GUIDE))
    file=HERE/"release.json"
    if file.exists():
        current=load(file)
        check(all(jobs.get(n)==h for n,h in current["monitoring"].items()),"attempt to replace a frozen job")
        if pub!=current:save(file,pub)
    else:save(file,pub)
    key=sha(file)
    emit(D/"release/ledger"/(key+".json"),pub)
    log=HERE/("locked.json" if fresh else "probe-release.json")
    if not log.exists():save(log,dict(utc=datetime.now(timezone.utc).isoformat(),release=key,summary=sha(HERE/"sources.json") if fresh else None))
    print("Registered",key,memory["f1"])
if __name__=="__main__":seal("--fresh" in sys.argv[1:])
