"""Audit the raw collection transports and verify release provenance separately."""
from evidence import *
from collections import Counter,defaultdict
import subprocess
def run():
    seal=frozen()
    plan=load(D/"analysis-plan-sha256.json")
    for k in ["comparison/score.py","comparison/evidence.py","comparison/paired.py","comparison/oracle.py",
              "comparison/prepare.py","source/agent_framework/scene_session.py",
              "source/mcp_services/scene_c/review_policy.py","source/mcp_services/scene_c/study.py",
              "source/mcp_services/scene_c/study_detector.py","source/mcp_services/scene_c/server.py"]:
        check(digest(D.parent/k)==plan["files"][k],"protocol-critical file changed: "+k)
    for key,repo in (("source",S),("host",D.parent/"RSPi")):
        check(subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()==plan[key],
              "wrong release")
    check(not subprocess.check_output(["git","-C",str(S),"diff","--name-only","HEAD","--","algorithms","RS-Weight"]),
          "algorithm change")
    inputs=load(D/"library.json")["inputs"]
    alg={k:digest(v["env"]["RS_WEIGHT_PATH"]) for k,v in CFG["detectors"].items()}
    raw=defaultdict(dict)
    used=Counter()
    aborted=[]
    for split,pins in (("val",inputs),("test",seal["receipts"])):
        for n,h in enumerate(pins,1):
            path=D/"pairs"/split/f"{n:03d}.json"
            check(digest(path)==h,"receipt changed")
            r=load(path)
            for row in r["cases"]:
                raw[r["transport"]][row["case"]]=[v["tool"] for v in row["first"]+row.get("second",[])]
    for service,expected in raw.items():
        p=D/"transport"/service
        observed=defaultdict(list)
        stopped=set()
        for file in sorted((p/"mcp-calls").glob("*.json")):
            c=load(file)
            group,name=Path(c["arguments"]["output_dir"]).relative_to(p/"job").parts[:2]
            t=c["tool"]
            check(t in TOOLS+REVIEW,"unknown action")
            observed[name].append(t)
            if c["status"]=="cancelled":
                stopped.add(name)
                aborted.append(dict(case=name,transport=service,file=file.name,step=t))
                continue
            check(c["status"]=="ok","service error")
            if c["service"] in ("tinycd","snunet"):
                resp=c["result"]["structuredContent"]
                prov=resp["provenance"]
                check(prov["device"]=="cpu" and prov["weight_sha256"]==alg[c["service"]],"detector drift")
                check(all(prov["inputs"][k]==c["arguments"][k] for k in ("image_before","image_after")),
                    "incorrect detector inputs")
        check(not set(expected)&stopped,"cancelled outputs used")
        check(set(observed)-set(expected)==stopped,"orphan collection calls")
        for name,seq in expected.items():
            check(seq==observed[name],"collection transport mismatch")
            used.update(seq)
    check(used[TOOLS[2]]==used[REVIEW[0]]==seal["accepted"]+int(np.load(D/"validation.npz")["ok"].sum()),
          "missing model calls")
    info=dict(source=plan["source"],host=plan["host"],config=PIN,verified_utc=now(),
              freeze=digest(D/"freeze.json"),weights=alg,accepted_tool_calls=dict(used),excluded_attempts=aborted)
    save(D/"collection-verified.json",info)
    print(info)
if __name__=="__main__":run()
