"""Read-only cross-check of the published local workbench package and portable recount."""
from evidence import *
from overview import published,verify_reports,PROJECT,O
import csv,subprocess,tempfile

ROOT=D.parent
def daily():
    servers=load(ROOT/"workbench/agent/mcp.json")["mcpServers"]
    check(set(servers)=={"scene_c","scene_c_study","scene_c_batch","rs_tasks"},"unexpected service")
    endpoint=servers["rs_tasks"]
    check(endpoint==load(ROOT/"cross_scene/release/endpoint.json"),"multi-task endpoint mismatch")
    check(endpoint["args"]==["-B","-m","mcp_services.cross_scene.gateway","--sha256",digest(ROOT/"cross_scene/release/workbench.json")],"multi-task pins")
    check({k:v for k,v in servers.items() if k!="rs_tasks"}==load(ROOT/"cross_scene/release/mcp.before.json")["mcpServers"],"original service changed")
    tools={"inspect","start","detect","review","statistics","diagnose"}
    evidence={}
    for mode in ("quick","strict"):
        paths=sorted((ROOT/"runs").glob(mode+"-*/result.json"),key=lambda f:f.stat().st_mtime_ns)
        path=next(f for f in reversed(paths) if load(f).get("workbench"))
        r=load(path)
        check(set(r["tools"])==tools and r["mode"]==mode,"unexpected daily tools")
        decision=r["decision"]
        actions=[item["tool"] for item in r["actions"]]
        check(all(not item["isError"] for item in r["actions"]),"failed MCP call")
        if mode=="quick":
            check(actions==["start","inspect","detect","review","statistics"] and
                  decision["public_delivery"] and decision["outcome"]=="estimate","daily flow")
            result=load(PROJECT/decision["result_path"])
            delivery=load(PROJECT/decision["delivery_dir"]/"report.json")
            check(result["independent_alignment_check"] is False and delivery["geometry_verified"] is False,
                  "geometry claim")
            check(all(result[k]==delivery[k]==decision[k] for k in ("changed_pixels","valid_pixels","region_count")),
                  "daily statistics")
        else:
            check(actions==["start","inspect"] and not decision["public_delivery"] and
                  decision["reason"]=="strict_measurement_unavailable" and "report" not in r,"strict flow")
        evidence[mode]=dict(path=str(path.relative_to(ROOT)),sha256=digest(path),steps=actions,reason=decision["reason"])
    return evidence

def provenance():
    seal=frozen()
    changes=load(D/"patch-verified.json")
    collection=load(D/"collection-verified.json")
    check(changes["sha256"]==digest(D/"scene-c-rspi.patch") and changes["base"]==collection["source"],
          "source patch drift")
    for repo,key in ((S,"source"),(ROOT/"RSPi","host")):
        head=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
        check(head==collection[key],"wrong revision "+key)
        subprocess.run(["git","-C",str(repo),"diff","--check"],check=True)
    for name,h in changes["files"].items():check(digest(S/name)==h,"changed file "+name)
    for kind,entry in CFG["detectors"].items():
        check(digest(entry["env"]["RS_WEIGHT_PATH"])==collection["weights"][kind],"model changed")
    check(collection["freeze"]==digest(D/"freeze.json") and len(seal["manifest"])==90,"selection drift")
    return changes["sha256"]

def standalone():
    archive=D/"RSPi-Scene-C-research.zip"
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        check(z.testzip() is None and all(Path(k).name==k for k in z.namelist()),"archive contents")
        for name in z.namelist():
            check(z.read(name)==(D/"discussion"/name).read_bytes(),"archive asset changed "+name)
        z.extractall(tmp)
        output=subprocess.check_output([sys.executable,"-I","-B","recount.py"],cwd=tmp)
        check(output==(tmp/"validation.txt").read_bytes(),"independent recount drift")
        return load(tmp/"recount-meta.json")["methods"]

def reports(methods):
    summary=published(O)
    audit=load(O/"audit.json")
    tasks,times,runs=verify_reports(audit["grouped"])
    check(runs==audit["grouped"],"changed shared receipts")
    for name,h in audit["files"].items():check(digest(D/name)==h,"changed overview input "+name)
    check(audit["tasks"]==tasks,"different native tasks")
    with (O/"summary.csv").open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    check(len(rows)==9,"missing published method")
    for row in rows:
        key=row["策略"]
        m=methods[key]
        check(all(float(row[k])==m[v] for k,v in [
           ("复核","reviews"),("总错误","errors"),("误报","FP"),("漏检","FN"),
           ("F1","f1"),("IoU","iou"),("覆盖母图","parents_touched")]),"metrics drift "+key)
        check(int(row["初检"])==2042 and (key in {"base","all"} or row["原生任务"]==tasks[key]),"task mapping")
    web=load(ROOT/"web-verified.json")
    check(web["project"]["rootPath"]==str(PROJECT),"wrong web project")
    status=load(D/"logs/web-status.json")
    check(status["method"]=="RSPi WebSocket" and status["project"]==web["project"]["id"]
          and status["task"]==summary["task"] and status["report"]==summary["report"]
          and any(f["type"]=="scene-review-outcome" for f in status["frames"]),"missing web command outcome")
    visible={r["task"]["taskId"]:r["hashes"] for r in web["reports"] if r["task"]["status"]=="done"}
    for f in [O/"published.json",*D.glob("*/*/published.json")]:
        pub=load(f)
        for file in [pub["report"],*pub["files"]]:
            check(visible[pub["task"]][Path(file).name]==digest(file),"web artifact changed")
    return dict(overview=summary["task"],project=web["project"]["id"],web_reports=len(visible),
                web_status_session=status["session"],verified_web_command=status["mode"],
                published_policies=len(rows),native_timings=len(times),tasks=tasks)

if __name__=="__main__":
    output=dict(daily=daily(),patch=provenance(),archive=digest(D/"RSPi-Scene-C-research.zip"))
    output.update(reports(standalone()))
    output["verified_utc"]=now()
    save(D/"verified-release.json",output)
    print("Verified daily actions, strict stop, source, models, paired intervals, selections, reports and web assets.")
    print(output["overview"],output["published_policies"],"policies,",output["web_reports"],"web reports")
