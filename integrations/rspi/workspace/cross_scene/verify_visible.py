"""Read-only loopback proof that the RSPi browser can open each native report and asset."""
import http.client,json,hashlib,re,sys,datetime
from pathlib import Path
from urllib.parse import quote
D=Path(__file__).resolve().parent
ROOT=D.parent
PROJ=(ROOT/"workbench/project").resolve(strict=True)
def request(path,binary=False):
    h=http.client.HTTPConnection("127.0.0.1",8766,timeout=30)
    try:
        h.request("GET",path,headers={"Origin":"http://127.0.0.1:8766"})
        r=h.getresponse()
        if r.status!=200:raise RuntimeError(f"Local RSPi response {r.status}")
        data=r.read(32*1024*1024)
        return data if binary else json.loads(data)
    finally:h.close()
def get(p):return json.loads(p.read_text())
def readback(modes):
    home=request("/",True)
    assert b"<html" in home and b"/assets/" in home
    project=next(t for t in request("/api/projects") if t["rootPath"]==str(PROJ))
    ROOTID=project["id"]
    assert project["name"]=="Scene C 变化监测工作台"
    url="/api/projects/"+ROOTID+"/tasks"
    jobs={r["taskId"]:r for r in request(url)}
    out={};n=0
    for mode in modes:
        if mode=="custom":
            doc=get(D/"runs/f81651639868290f/report/published.json")
        else:
            assert mode in {"check","all","control","mixed","sensors","sensorcheck","generic","overview","nextprobe","nextmix","nextcontrol","nextbase","nextagent","guideonly","memoryonly","joinedbase","joinedrule","dsprobe","dsfresh","dsmix","dsbase","tinyfixed"}
            rec=get(D/"logs"/("web-"+mode+".json"))
            assert rec["project"]==ROOTID and rec["mode"]==mode and re.fullmatch("[0-9a-f]{16}",rec["batch"])
            f=D/"metrics" if mode=="overview" else D/("runs" if mode in ("all","check") else "panels")/rec["batch"]
            doc=get(f/"report/published.json")
            assert rec["task"]==doc["task"]
        tid=doc["task"];assert re.fullmatch(r"t-[0-9a-f-]+",tid) and jobs[tid]["status"]=="done"
        item=request(url+"/"+tid)["manifest"]
        address=Path(doc["report"]).resolve(strict=True)
        assert address==PROJ/"outputs"/tid/"report.md" and item["report"]["path"]==str(address.relative_to(PROJ))
        assets={a["localPath"] for a in item["assets"]}
        hashes={}
        for p in [address,*(Path(x) for x in doc["files"])]:
            assert p.is_relative_to(PROJ/"outputs"/tid) and p.resolve(strict=True)==p
            local=str(p.relative_to(PROJ))
            assert p==address or local in assets
            data=request("/api/files/"+ROOTID+"/"+quote(local),True)
            assert data==p.read_bytes()
            hashes[p.name]=hashlib.sha256(data).hexdigest()
        assert hashes["report.md"]==doc["reportHash"]
        out[mode]=dict(task=tid,hashes=hashes)
        n+=len(hashes)
    log=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),project=project["name"],id=ROOTID,reports=out,files=n)
    f=D/"metrics"/("visible-final.json" if "overview" in modes else "visible-precheck.json")
    f.write_text(json.dumps(log,ensure_ascii=False,sort_keys=True,indent=2)+"\n")
    print(project["name"],len(out),"workbench reports",n,"files verified on loopback")
if __name__=="__main__":
    readback(["check","all","custom"] if sys.argv[1:]==["--early"] else
       ["check","all","custom","control","mixed","sensors","sensorcheck","generic","nextprobe","nextmix","nextcontrol","nextbase","nextagent","guideonly","memoryonly","joinedbase","joinedrule","dsprobe","dsfresh","dsmix","dsbase","tinyfixed","overview"])
