"""Offline reconstruction of the additional, previously registered panels. Works in the exported ZIP."""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil,sys,json,hashlib
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import provider_math as p,verify_ds,policy_compare as policy,fixed_math as fixed,ds_usage,verify_quick
from confirm_math import need
from contribution import filehash as sha,readjson as read
SMALL="5546b3c49778ebbb2a8746a4cc34d363d7003d7dd5c957f82930fe7c35dabaec"
FIXED="297dfbaa00f487f3ecdc825a38aa4249ab3e0cae4a867815f184e1c2a29865f4"
CORRECTION="c3532880c7668ede4fd2236f275be5d3bfafc9fcbcdd10f33e2850c53831b104"
SCHED={"agent":"confirmation/fresh","mix":"confirmation/development","dsfresh":"deepseek/dsfresh","dsmix":"deepseek/dsmix"}
DOCS=("DEEPSEEK","DS_READBACK","BUILDING_FIXED","POLICIES","PROVIDER_RECOUNT")
PROGRAMS=("extra_recount.py","ds_usage.py","verify_ds.py","verify_quick.py","provider_math.py","policy_compare.py","fixed_math.py")
def material():
    files={
     "deepseek/usage.json":"usage.json","deepseek/lock.json":"ds-lock.json","deepseek/readback.json":"ds-readback.json",
     "deepseek/pilot-ok.json":"dsprobe-results.json","deepseek/comparisons.json":"agent-comparisons.json",
     "specialist/lock.json":"single-lock.json","scheduling/forms.json":"forms.json"}
    for f in ("counts.csv","results.json","evidence.json"):files["specialist/"+f]="single-"+f
    for f in ("counts.csv","results.json","decisions.csv"):files["deepseek/sample100/"+f]="sample100-"+f
    for name in verify_ds.NAMES:
        for f in ("counts.csv","requests.csv","results.json","evidence.json"):files["deepseek/"+name+"/"+f]=name+"-"+f
    files["deepseek/dsmix/sensor.csv"]="dsmix-sensor.csv"
    for tag in SCHED:files["scheduling/"+tag+".json"]="schedule-"+tag+".json"
    for s in DOCS:files["protocol/"+s+".md"]=s+".md"
    need(len(files)==len(set(files.values())),"overlapping verification files")
    return files
def cleaned(obj):
    if type(obj)==list:return [cleaned(v) for v in obj]
    if type(obj)==dict:return {k:cleaned(v) for k,v in obj.items() if k!="session"}
    return obj
def pack(root,stage,include):
    for name in (*PROGRAMS,"DeepSeek与规则调度.md","固定流程对照.html"):include(root/name)
    include(root/"metrics/upstream.json")
    for source,filename in material().items():
        if source.endswith(("evidence.json","pilot-ok.json")):
            dest=stage/filename
            need(not dest.exists(),"already in packet")
            dest.write_text(json.dumps(cleaned(read(root/source)),ensure_ascii=False,indent=2,sort_keys=True)+"\n")
        else:include(root/source,filename)
    q=root/"deepseek/sample100"
    import zipfile
    need(sha(q/"小样本复算.zip")==SMALL,"early packet changed")
    with zipfile.ZipFile(q/"小样本复算.zip") as z:
        for name in ("counts.csv","decisions.csv","results.json","verify_quick.py"):
            need((q/name).read_bytes()==z.read(name),"changed interim record")
def reconstruct(source,dest):
    files=material()
    for key in ("history.json","analysis-lock.json"):files["confirmation/"+key]=key
    for key in ("fresh","development"):
        for f in ("counts.csv","requests.csv","results.json"):
            files["confirmation/"+key+"/"+f]=key+"-"+f
    for key,name in (("paired/lock.json","paired-lock.json"),("paired/joined.csv","joined.csv")):files[key]=name
    for key in ("counts.csv","decisions.csv","worst_bound_counts.csv"):files["metrics/monitoring/a16768da247d3fb1/"+key]=key
    for name in PROGRAMS:files[name]=name
    for path,localized in files.items():
        target=dest/path;target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(source/localized,target)
def pinned(root):
    b=root/"deepseek";s=root/"specialist"
    need(sha(b/"lock.json")==verify_ds.LOCK and sha(b/"readback.json")==CORRECTION and sha(s/"lock.json")==FIXED,"wrong release")
    lock=read(b/"lock.json")
    rev=read(b/"readback.json")
    single=read(s/"lock.json")
    need(rev["parent"]==verify_ds.LOCK and lock["parent"]==single["parent"]==sha(root/"paired/lock.json"),"missing history")
    for spec,key in ((lock,"protocol/DEEPSEEK.md"),(rev,"protocol/DS_READBACK.md"),(single,"protocol/BUILDING_FIXED.md"),(single,"fixed_math.py")):
        need(sha(root/key)==spec["files"][key],"different plan "+key)
    for src,h in single["references"].items():
        if src.endswith("evidence.json") and not (root/src).exists():continue
        need(sha(root/src)==h,"different baseline "+src)
    return lock
def verify(root,draws):
    b=root/"deepseek";s=root/"specialist"
    lock=pinned(root)
    pilot=read(b/"pilot-ok.json")
    need(pilot["valid"]==pilot["delivery"]["correct_delivery"]==9 and pilot["seal"]==lock["jobs"]["dsprobe"],"wrong pilot")
    receipts=dict(dsprobe=pilot["stats"])
    for name in verify_ds.NAMES:
        ev=read(b/name/"evidence.json")
        receipts[name]=ev["api"]
        need(ev["executions"][name]["pin"]==lock["jobs"][name] and ev["name"]==name,"wrong workbench batch")
        for mode,row in ev["executions"].items():need(row["batch"]==ev["web"][mode]["batch"],"different batch")
    use=ds_usage.check_public(read(b/"usage.json"),receipts)
    print(f'有效调用 {use["api"]:,} 次，无确认回执预留 {use["held"]} 次，合计上界 {use["maximum"]/ds_usage.UNIT:.8f} 元。')
    verify_ds.run(b,draws)
    verify_quick.verify(b/"sample100")
    ev=read(s/"evidence.json")
    need(ev["analysis"]==FIXED and ev["results"]==sha(s/"results.json") and ev["counts"]==sha(s/"counts.csv"),"wrong single-model data")
    need(sum(ev["sizes"].values())==1559 and sum(ev["windows"].values())==3083,"wrong crop schedule")
    fixed.verify(s,draws)
    vocab=policy.vocabulary(root/"scheduling/forms.json")
    need(vocab["protocol"]==sha(root/"protocol/POLICIES.md") and len(vocab["forms"])==2053,"different input types")
    history=read(root/"confirmation/history.json")
    for key,path in SCHED.items():
        expected=read(root/"scheduling"/(key+".json"))
        actual=policy.calc(root/path,vocab,history,draws)
        if not draws:expected["measurements"]["rules"].pop("bootstrap")
        need(actual==expected,"inconsistent policy "+key)
    return p.run(root,draws)
def run(home=HERE,draws=0):
    if (home/"deepseek/lock.json").exists():return verify(home,draws)
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)
        reconstruct(home,dest)
        return verify(dest,draws)
if __name__=="__main__":run(draws=5000 if "--bootstrap" in sys.argv else 0)
