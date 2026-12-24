"""Verify local pre-analysis snapshots and completed workbench evidence without model dependencies."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import json
import zipfile

ROOT=Path(__file__).resolve().parent
PLAN="dc2d67bb36e60ec9be1a6869f146013cb12a6fc3ed4570c53f937302b202abe8"
RELEASE="c6f0d9420a832a91e57c24eaaf0637fe919eab8f6c7de6f28bee50eb5af9fc7b"
CONFIRM="d2f9b77de285866a3d7a72c42d10dce7fe412f7b68663fbcd57cda672d88d281"
FOLLOWUP="3c3dacce47dd1885634876266f8d9eab80d359c679588369149a33bca8115d9e"
EXTRA=("nextprobe","nextagent","nextbase","nextmix","nextcontrol")
JOBS={"mixedlocal":"mixed","mixedrule":"control","generic":"generic","geoall":"sensors","georule":"sensorcheck"}
ADDITIONAL=("guideonly","memoryonly","joinedbase","joinedrule")
LOCK3="7950e939ef0871eda6a6ff94b9d98388cfeedef4f9c4625bf5d8394e1a031c22"
LANGUAGE={"dsprobe":"nextprobe","dsfresh":"nextagent","dsmix":"nextmix","dsbase":"nextbase"}
LOCK_DS="1a49fc0798a18e31274ffc9b56a3b80e84e68af1afed677be4a21d903d239ff7"
REV_DS="c3532880c7668ede4fd2236f275be5d3bfafc9fcbcdd10f33e2850c53831b104"
LOCK_FIXED="297dfbaa00f487f3ecdc825a38aa4249ab3e0cae4a867815f184e1c2a29865f4"
JOBS.update({name:name for name in (*EXTRA,*ADDITIONAL,*LANGUAGE)})
def require(ok,reason):
    if not ok:raise ValueError(reason)
def read(path):
    return json.loads((ROOT/path).read_bytes())
def sha(path,expected=None):
    h=hashlib.sha256()
    with (ROOT/path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    actual=h.hexdigest()
    if expected is not None:require(actual==expected,f"Digest mismatch in {path}")
    return actual
def check_frozen():
    sha("protocol/analysis-stage.json",PLAN)
    stage=read("protocol/analysis-stage.json")
    sha("release/workbench.json",RELEASE)
    release=read("release/workbench.json")
    require(release["monitoring"]==stage["job_seals"],"Panel list changed")
    require(read("release/endpoint.json")["args"][-1]==RELEASE,"Workbench MCP endpoint drift")
    values={}
    def files(pins):
        for p,h in pins.items():
            key=(ROOT/p).resolve()
            if key not in values:values[key]=sha(key,h)
            require(values[key]==h,"Inconsistent code pins")
    registered=dict(stage["files"])
    source="verify_mixed.py"
    original="archive/analysis-stage/"+source
    registered[original]=registered.pop(source)
    files(registered)
    revision=sha(source,"6da2a34551b862d7381c9d1eb9512f7bc9ae99ff698635bcc14d9cfa9e0847a1")
    old=(ROOT/original).read_bytes()
    at=b'if mode in ("mixed","control") else "runs"'
    to=b'if mode in ("mixed","control","generic","sensors","sensorcheck") else "runs"'
    require(old.count(at)==1 and (ROOT/source).read_bytes()==old.replace(at,to),"unexpected change beyond panel path correction")
    files(release["files"])
    jobs={}
    sha("confirmation/analysis-lock.json",CONFIRM)
    sha("confirmation/release.json",FOLLOWUP)
    extra=read("confirmation/analysis-lock.json")
    more=read("confirmation/release.json")
    require(more["monitoring"]==extra["jobs"] and set(extra["jobs"])==set(EXTRA),"follow-up list drift")
    require(more["base"]==RELEASE and extra["release"]==FOLLOWUP,"wrong release chain")
    files(more["files"])
    files(extra["files"])
    sha("paired/lock.json",LOCK3)
    lock=read("paired/lock.json")
    require(lock["parent"]==CONFIRM and set(lock["jobs"])==set(ADDITIONAL),"matched comparison drift")
    sha("paired/release.json",lock["release"])
    addition=read("paired/release.json")
    require(addition["monitoring"]==lock["jobs"] and addition["previous"]==FOLLOWUP and addition["base"]==RELEASE,"incorrect parent")
    files(addition["files"]);files(lock["files"])
    def supplement(name,pin,modes):
        sha(name+"/lock.json",pin)
        record=read(name+"/lock.json")
        require(record["parent"]==LOCK3 and set(record["jobs"])==set(modes),name+" changed protocol")
        sha(name+"/release.json",record["release"])
        config=read(name+"/release.json")
        require(config["previous"]==lock["release"] and config["base"]==RELEASE and
                config["monitoring"]==record["jobs"],name+" altered branch")
        files(record["files"])
        files(config["files"])
        files(record.get("references",{}))
        return record
    ds=supplement("deepseek",LOCK_DS,LANGUAGE)
    sha("deepseek/readback.json",REV_DS)
    revision_ds=read("deepseek/readback.json")
    require(revision_ds["parent"]==LOCK_DS and revision_ds["utc"]>ds["utc"],"invalid publication revision")
    files(revision_ds["files"])
    tiny=supplement("specialist",LOCK_FIXED,["tinyfixed"])
    sha("protocol/tinyfixed.job.json",tiny["jobs"]["tinyfixed"])
    one=read("protocol/tinyfixed.job.json")
    files(one["code"])
    pins=stage["job_seals"]|extra["jobs"]|lock["jobs"]|ds["jobs"]
    for name,pin in pins.items():
        cfgpath=f"protocol/{name}.job.json"
        sha(cfgpath,pin)
        job=read(cfgpath)
        files(job["code"])
        sha(f"protocol/{name}.entries.json",job["entries"])
        sha(f"protocol/{name}.answers.json",job["evidence_key"])
        entries=read(f"protocol/{name}.entries.json")
        require(len(entries)==job["count"]==len(job["order"]) and set(entries)==set(job["order"]),name+" request keys")
        order=sorted(entries,key=lambda k:hashlib.sha256(("monitoring-mixed-workbench-v1/"+k).encode()).hexdigest())
        require(order==job["order"],name+" invalid order")
        jobs[name]=job
    require(jobs["mixedrule"]["entries"]==jobs["mixedlocal"]["entries"]==stage["main_inputs"],"changed RGB inputs")
    require(jobs["geoall"]["entries"]==jobs["georule"]["entries"],"changed sensor inputs")
    for first,other in (("mixedrule","mixedlocal"),("generic","mixedlocal"),("geoall","georule")):
        for k in ("evidence_key","order"):
            require(jobs[first][k]==jobs[other][k],k+" drift")
    require(jobs["mixedlocal"]["count"]==593 and jobs["geoall"]["count"]==494,"incomplete monitoring requests")
    require(set(jobs["mixedlocal"]["order"]).isdisjoint(jobs["geoall"]["order"]),"duplicate request identifier")
    fresh=jobs["nextagent"]
    for name in ("nextcontrol","nextbase","nextagent"):
        for k in ("order","entries","evidence_key","count","reset_after","code"):
            require(jobs[name][k]==fresh[k],name+" unexpected "+k)
    require([jobs[k]["variant"] for k in ("nextbase","nextagent","nextcontrol","nextmix")]==["original","assisted","rules","assisted"],"changed intervention")
    require(fresh["count"]==extra["n"]==966 and jobs["nextcontrol"]["controls_expected"]==3544,"fresh count")
    require(fresh["history"]==more["history"] and fresh["entries"]==extra["inputs"] and fresh["evidence_key"]==extra["answers"],"changed inputs")
    require(hashlib.sha256("\n".join(fresh["order"]).encode()).hexdigest()==extra["order"],"fresh order changed")
    require(extra["duplicate_frames"]==extra["overlap_requests"]==0 and extra["prior_frames"]+extra["frames"]==3118,"frame inventory")
    merged=jobs["nextmix"]["order"]
    require(set(merged)==set(jobs["mixedlocal"]["order"]+jobs["geoall"]["order"]) and len(merged)==1087,"development queue")
    require(set(fresh["order"]).isdisjoint(merged),"duplicated request IDs")
    for suffix in ("entries","answers"):
        want=read(f"protocol/mixedlocal.{suffix}.json")|read(f"protocol/geoall.{suffix}.json")
        require(want==read(f"protocol/nextmix.{suffix}.json"),"development items differ")
    for name,arm in zip(ADDITIONAL,("guide","memory","original","rules")):
        baseline=jobs["nextagent" if name in ADDITIONAL[:2] else "nextmix"]
        cfg=jobs[name]
        for key in ("count","order","entries","evidence_key","fixed","reset_after"):
            require(cfg[key]==baseline[key],name+" unmatched "+key)
        require(cfg["variant"]==arm and cfg["mode"]==("rules" if name=="joinedrule" else "local"),name+" different arm")
        require(cfg["history"]==(fresh["history"] if name=="memoryonly" else None),name+" wrong memory")
    for name,peer in LANGUAGE.items():
        cfg=jobs[name]
        for key in ("count","order","entries","evidence_key","fixed","controls_expected"):
            require(cfg[key]==jobs[peer][key],name+" different "+key)
        require(cfg["mode"]=="deepseek" and cfg["model"]=="deepseek-flash" and cfg["reset_after"]==1024,name+" backend")
        require(cfg["variant"]==("original" if name=="dsbase" else "assisted") and
            cfg["history"]==(None if name=="dsbase" else fresh["history"]),name+" intervention mismatch")
    for tag in ("mixedlocal","nextagent"):
        ref=jobs[tag]
        for dest,key in (("order","order"),("entries","entries"),("answers","evidence_key")):
            require(one[dest][tag]==ref[key],"fixed model "+tag+" "+dest)
        require(one["windows"][tag]==one["sizes"][tag+"_256"]+4*one["sizes"][tag+"_512"],tag+" window count")
    require(sum(one["windows"].values())==3083 and sum(one["sizes"].values())==one["count"]==1559,"single-model support")
    require(one["weight"]=="743645b87199c96bd0c3271ae5df6f0918b3f1d84618dfb9396843ca08ee4a3e","wrong model weights")
    return dict(snapshot=PLAN,release=RELEASE,registered=stage["utc"],unique_files=len(values),jobs=pins|tiny["jobs"],
        deepseek=dict(snapshot=LOCK_DS,registered=ds["utc"],release=ds["release"],readback=REV_DS),
        specialist=dict(snapshot=LOCK_FIXED,registered=tiny["utc"],release=tiny["release"]),
        additional=dict(snapshot=LOCK3,release=lock["release"],registered=lock["utc"]),
        followup=dict(snapshot=CONFIRM,release=FOLLOWUP,registered=extra["utc"]),reader_update=dict(original=registered[original],corrected=revision,note=sha("protocol/READBACK.md")))
def final(result):
    visible=read("metrics/visible-final.json")
    web=visible["reports"]
    require(set(web)==set(JOBS.values())|{"overview","custom","all","check","tinyfixed"},"missing loopback report")
    for mode,item in web.items():
        task=item["task"]
        require(task.startswith("t-") and Path(task).name==task,"invalid workbench task ID")
        if mode!="custom":require(read(f"logs/web-{mode}.json")["task"]==task,mode+" web task")
        dest=ROOT.parent/"workbench"/"project"/"outputs"/task
        for name,h in item["hashes"].items():
            hits=[p for p in dest.rglob(name) if p.is_file() and sha(p)==h]
            require(len(hits)==1,mode+" local workbench evidence "+name)
    runs={}
    for name,mode in JOBS.items():
        batch=read(f"logs/web-{mode}.json")["batch"]
        base=f"panels/{batch}"
        tr=read(base+"/transport.json")
        closed=read(base+"/closed.json")
        sha(base+"/closed.json",tr["receipt"]["sha256"])
        sha(base+"/live.json",closed["live_sha256"])
        require(closed["seal"]==result["jobs"][name] and closed["batch"]==batch and closed["name"]==name,mode+" run drift")
        recorded=read(f"protocol/{name}.job.json")
        require(set(closed["receipts"])==set(recorded["order"]),mode+" receipts")
        require(read(base+"/live.json")["order"]==recorded["order"],mode+" batch order")
        runs[mode]=dict(batch=batch,requests=len(closed["receipts"]),status=closed["status"],receipt=tr["receipt"]["sha256"])
    single=read("specialist/evidence.json")
    batch=read("logs/web-tinyfixed.json")["batch"]
    base="panels/"+batch
    tr=read(base+"/transport.json")
    closed=read(base+"/closed.json")
    sha(base+"/closed.json",tr["receipt"]["sha256"])
    require(tr["release"]==result["specialist"]["release"] and closed["seal"]==result["jobs"]["tinyfixed"] and
        single["analysis"]==LOCK_FIXED and tr["receipt"]["sha256"]==single["receipts"],"single-model proof")
    fixed=read("protocol/tinyfixed.job.json")
    require(single["web"]["task"]==web["tinyfixed"]["task"] and single["web"]["batch"]==closed["batch"]==batch and
        closed["weight"]==fixed["weight"]==single["weight"],"single-model identity")
    require(closed["sizes"]==fixed["sizes"]==single["sizes"] and closed["windows"]==fixed["windows"]==single["windows"] and
        set(closed["receipts"])==set(fixed["order"]["mixedlocal"]+fixed["order"]["nextagent"]),"single-model requests")
    for k,h in closed["receipts"].items():
        sha(base+"/records/"+k+".json",h)
    sha("specialist/counts.csv",single["counts"])
    sha("specialist/results.json",single["results"])
    runs["tinyfixed"]=dict(batch=batch,requests=len(closed["receipts"]),windows=sum(closed["windows"].values()),receipt=single["receipts"])
    from sys import path as module_path
    module_path.insert(0,str(ROOT))
    import audit_no_m3
    m3=audit_no_m3.compute()
    require(m3==read("metrics/no-m3.json") and audit_no_m3.explain(m3)==(ROOT/"M3移除核验.md").read_text(encoding="utf-8"),"M3 audit drift")
    for mode,record in runs.items():
        require(all(record[k]==m3["batches"][mode][k] for k in ("batch","requests","receipt")),"M3 batch evidence "+mode)
    result["m3"]=m3["total"]
    gallery=read("metrics/gallery.json")
    sha("逐图核验.html",gallery["sha256"])
    require(gallery["rows"]==593 and gallery["masks"]["fixed"]==2184 and
        gallery["verified_pngs"]==3*593+sum(gallery["masks"].values()),"incomplete mask index")
    for mode in ("mixed","control"):
        require(gallery["reports"][mode]==web[mode]["task"],mode+" gallery task ID")
    g=read("confirmation/gallery-proof.json")
    sha("复验逐图核验.html",g["sha256"])
    require(g["rows"]==966 and g["masks"]["fixed"]==3544 and g["verified_pngs"]==3*966+sum(g["masks"].values()),"fresh gallery")
    for k,mode in (("agent","nextagent"),("rules","nextcontrol"),("original","nextbase")):
        require(g["reports"][k]==web[mode]["task"] and g["masks"][k]==read("confirmation/fresh/evidence.json")["equality"]["identical_"+k],k+" gallery mismatch")
    overview=read("metrics/report/audit.json")
    for phase in ("fresh","development"):
        base="confirmation/"+phase+"/"
        proof=read(base+"evidence.json")
        require(proof["analysis"]==CONFIRM,"different registered analysis")
        for item in ("counts","requests"):sha(base+item+".csv",proof[item])
        for name,w in proof["web"].items():
            require(w["task"]==web[name]["task"] and runs[name]["batch"]==w["batch"],"proof-to-report link "+name)
        require(overview["followup"][phase]["result"]==read(base+"results.json"),"different published results")
    for phase in ("joined","factors"):
        evidence=read("paired/"+phase+"-evidence.json")
        require(evidence["analysis"]==LOCK3,"auxiliary release mismatch")
        sha("paired/"+phase+".csv",evidence["decisions"])
        for mode,w in evidence["web"].items():
            require(web[mode]["task"]==w["task"] and runs[mode]["batch"]==w["batch"],"different matched job "+mode)
        require(overview["paired"][phase]["result"]==read("paired/"+phase+"-results.json"),"unmatched supplementary results")
    extra=overview["supplements"]
    combined=read("metrics/report/evidence.json")
    require(set(combined["workbench"])==set(web)-{"custom","overview"} and len(web)==23,"incomplete summary")
    for tag,row in combined["workbench"].items():
        require(row["task"]==web[tag]["task"] and row["report_sha256"]==web[tag]["hashes"]["report.md"],"workbench report mismatch "+tag)
        for name,h in row["artifacts"].items():require(h==web[tag]["hashes"][name],"different file "+name)
    require(combined["deepseek"]==result["deepseek"] and combined["specialist"]==result["specialist"],"wrong branch pin")
    require(extra["single"]==read("specialist/results.json"),"single-model summary drift")
    require(extra["usage"]==read("deepseek/usage.json") and extra["comparisons"]==read("deepseek/comparisons.json"),"different provider summary")
    require(extra["usage"]["totals"]["maximum"]<=980_000_000 and not (ROOT/"deepseek/relay.json").exists(),"credential relay still active or cost mismatch")
    for tag in LANGUAGE:
        b="panels/"+runs[tag]["batch"]
        close=read(b+"/closed.json")
        require(close["billing"]==extra["usage"]["panels"][tag]["usage"],"wrong usage "+tag)
        require(read(b+"/transport.json")["release"]==result["deepseek"]["release"],"wrong provider release")
        if tag=="dsprobe":
            require(read("deepseek/pilot-ok.json")["valid"]==9,"pilot missing")
            continue
        where="deepseek/"+tag+"/"
        evidence=read(where+"evidence.json")
        require(evidence["analysis"]==LOCK_DS and evidence["name"]==tag,"mismatched provider job")
        for field in ("counts","requests"):sha(where+field+".csv",evidence[field])
        require(read(where+"results.json")==extra["results"][tag],"published analysis mismatch")
        for mode,record in evidence["web"].items():
            require(record["task"]==web[mode]["task"] and record["batch"]==runs[mode]["batch"],"wrong DS comparison")
    for stage,scores in extra["policies"].items():
        require(read("scheduling/"+stage+".json")==scores,"different offline route "+stage)
    for mode,filename,count,nfixed in (("dsfresh","DeepSeek逐图核验.html",966,3544),("sample100","小样本逐图核验.html",100,375)):
        doc=read("deepseek/"+mode+"/gallery-proof.json")
        sha(filename,doc["sha256"])
        require(doc["rows"]==count and doc["masks"]["fixed"]==nfixed and doc["source"]==g["sha256"],"provider gallery support")
        require(doc["verified_pngs"]==3*count+sum(doc["masks"].values()),"provider gallery count")
        require(doc["reports"]["original"]==web["nextagent"]["task"] and doc["reports"]["rules"]==web["nextcontrol"]["task"],"gallery evidence")
        if mode=="dsfresh":
            require(doc["reports"]["agent"]==web[mode]["task"] and doc["masks"]["agent"]==extra["results"][mode]["primary"]["n"],"DS gallery evidence")
    sha("deepseek/sample100/小样本复算.zip","5546b3c49778ebbb2a8746a4cc34d363d7003d7dd5c957f82930fe7c35dabaec")
    require(extra["comparisons"]["prefix"]["requests"]==100,"missing prefix audit")
    packet=read("metrics/packet.json")
    file="变化监测-独立复算.zip"
    sha(file,packet["sha256"])
    with zipfile.ZipFile(ROOT/file) as pkg:
        require(pkg.testzip() is None and len(pkg.namelist())==packet["files"],"packet damage")
        from sys import path as modules
        modules.insert(0,str(ROOT))
        import extra_recount
        for p,inzip in extra_recount.material().items():
            if p.endswith(("evidence.json","pilot-ok.json")):
                require(extra_recount.cleaned(read(p))==json.loads(pkg.read(inzip)),"different redacted proof "+p)
            else:require((ROOT/p).read_bytes()==pkg.read(inzip),"different supplemental file "+p)
        require(pkg.read("M3移除核验.md").decode()==audit_no_m3.explain(m3).replace("(metrics/no-m3.json)","(no-m3.json)"),"M3 report")
        for p,inzip in (("metrics/no-m3.json","no-m3.json"),("固定流程对照.html","固定流程对照.html"),("DeepSeek与规则调度.md","DeepSeek与规则调度.md"),
                        ("变化监测实测.html","变化监测实测.html"),("metrics/report/comparison.png","comparison.png"),
                        ("metrics/report/report-detail.md","report-detail.md"),("metrics/combined/requests.csv","requests.csv"),
                        ("独立复验.html","独立复验.html"),("组会摘要.md","组会摘要.md"),
                        ("paired/factors.csv","factors.csv"),("paired/joined.csv","joined.csv"),
                        ("paired/factors-results.json","factors-results.json"),("paired/joined-results.json","joined-results.json"),
                        ("confirmation/fresh/counts.csv","fresh-counts.csv"),("confirmation/development/counts.csv","development-counts.csv"),
                        ("confirmation/fresh/requests.csv","fresh-requests.csv"),("confirmation/development/requests.csv","development-requests.csv")):
            require((ROOT/p).read_bytes()==pkg.read(inzip),"different from report "+p)
    require(len({v["task"] for v in web.values()})==len(web),"duplicate workbench task")
    result.update(verified=datetime.now(timezone.utc).isoformat(),reports={k:v["task"] for k,v in web.items()},
        web_files=visible["files"],runs=runs,sha256={p:sha(p) for p in [file,"变化监测实测.html",
            "metrics/report/report-detail.md","metrics/report/comparison.png","metrics/visible-final.json","metrics/packet.json",
            "M3移除核验.md","metrics/no-m3.json","audit_no_m3.py",
            "独立复验.html","组会摘要.md","复验逐图核验.html","confirmation/gallery-proof.json",
            "固定流程对照.html","DeepSeek与规则调度.md","DeepSeek逐图核验.html","小样本逐图核验.html",
            "deepseek/usage.json","deepseek/comparisons.json","deepseek/sample100/小样本复算.zip",
            "deepseek/dsfresh/results.json","deepseek/dsbase/results.json","deepseek/dsmix/results.json",
            "specialist/results.json","specialist/counts.csv","scheduling/forms.json","metrics/upstream.json",
            "paired/factors-results.json","paired/joined-results.json","paired/factors.csv","paired/joined.csv",
            "confirmation/fresh/results.json","confirmation/development/results.json","metrics/deployment.json","metrics/gallery.json","逐图核验.html","metrics/input-audit.json","metrics/sources.json","metrics/combined/results.json"]})
    f=ROOT/"metrics"/"final-verified.json"
    f.write_text(json.dumps(result,sort_keys=True,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(len(web),"workbench reports,",visible["files"],"read-back files, release and packet match")
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--preflight",action="store_true")
    args=parser.parse_args()
    evidence=check_frozen()
    print(evidence["unique_files"],"pinned files,",len(evidence["jobs"]),"sealed configurations agree")
    if not args.preflight:final(evidence)
