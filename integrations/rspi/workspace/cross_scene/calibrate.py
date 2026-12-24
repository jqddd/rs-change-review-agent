"""Verify native receipts and fit the prespecified routing library using validation only."""
from setup_tools import *
from report import conf,score,readmask,pinned,check,csvout,pct
from mcp_services.cross_scene.arms import NAMES,CHECKPOINTS,qsha
from mcp_services.cross_scene.router import LE,WH,SN,describe,choose
from collections import Counter,defaultdict
import re,time
def stack(c):
    return {k:sum(r[k] for r in c) for k in ("tn","tp","fp","fn","ignored")}
def jobs(batch,phase):
    check(re.fullmatch(r"[0-9a-f]{16}",batch),"batch")
    b=D/"studies"/batch
    transport=load(b/"transport.json")
    c=load(pinned(b/"closed.json",transport["receipt"]["sha256"]))
    check(transport["server"]=="rs_cross_scene_workbench" and c["phase"]==phase and c["batch"]==batch,"wrong host")
    p=D/"protocol"/(c["name"]+".arm.json");doc=load(pinned(p,c["seal"]))
    keys=load(p.with_name(c["name"]+".keys.json"))
    labels=keys["labels"]
    check(len(doc["items"])==len(labels)==len(c["receipts"]) and c["count"]==len(labels),"missing row")
    for j in doc["items"]:
        k=j["id"];item=labels[k]
        check(item["split"]==("val" if phase=="validation" else "test") and item["id"]==k,"split")
        row=load(pinned(b/"records"/(k+".json"),c["receipts"][k]))
        check(row["id"]==k and set(row["arms"])==(set(NAMES) if phase=="validation" else {*NAMES,"agent"}),"missing arm")
        for r in ("before","after"):
            check(j['hashes'][r]==item["hashes"][r],"input changed")
            pinned(Path(item["paths"][r]),item["hashes"][r])
        for name,v in row["arms"].items():
            tool=v["tool"];check(name==tool or name=="agent" and row["choice"]["tool"]==tool,"choice")
            if not Path(v["record"]).resolve().is_relative_to(b/"mcp/job"/k):raise ValueError("run directory mismatch")
            record=load(pinned(Path(v["record"]),v["record_sha256"]))
            m=readmask(pinned(Path(v["mask"]),v["sha256"]))
            check(hashlib.sha256(m.tobytes()).hexdigest()==v["pixel_hash"] and int(m.sum())==v['reported'] and m.shape==(256,256),"bad mask")
            pr=record["provenance"]
            check(pr["weight_sha256"]==CHECKPOINTS[tool][1] and all(pr["inputs"]["image_"+r]==item["paths"][r] for r in ("before","after")),"wrong detector binding")
            check(any(x["path"]==v["mask"] and x["kind"]=="mask_label" for x in record["artifacts"]),"wrong mask binding")
        truth=readmask(pinned(Path(item["paths"]["target"]),item["hashes"]["target"]))
        for name,v in row["arms"].items():v["conf"]=conf(readmask(v["mask"]),truth)
        yield item,row
def calibration(batch):
    out=[]
    for item,row in jobs(batch,"validation"):
        out.append(dict(id=item["id"],domain=item["domain"],parent=item["parent"],features=row["features"],
             counts={name:v["conf"] for name,v in row["arms"].items()},cost={name:v["seconds"] for name,v in row["arms"].items()}))
    path=D/"reference"/(batch+".validation.json");save(path,out)
    for g in sorted({r['domain'] for r in out}):
        rows=[r for r in out if r["domain"]==g]
        print(g,len(rows),[(NAMES[n],pct(score(stack([r["counts"][n] for r in rows]))["f1"])) for n in NAMES],flush=True)
    print("verified",len(out)*len(NAMES),sha(path))
def fit(batches):
    rows=[];domains=[]
    for k in batches:
        rows.extend(load(D/"reference"/(k+".validation.json")))
    assert len({r["id"] for r in rows})==len(rows)
    domains=sorted({r["domain"] for r in rows})
    def library(groups):
        subset=[r for r in rows if r["domain"] in groups]
        utility={n:[score(stack([r["counts"][n] for r in subset if r["domain"]==g]))["f1"] or 0. for g in groups] for n in NAMES}
        return dict(features=[r["features"] for r in subset],classes=[groups.index(r["domain"]) for r in subset],
             profiles=["P"+str(i) for i,g in enumerate(groups)],utility=utility,
             strategy="15-neighbour inverse-distance weighted validation pixel F1")
    main=library(domains);blind=library(["levir","whu"])
    simple={**blind,"utility":{LE:[1.,0.],WH:[0.,1.]},"strategy":"15-neighbour appearance match to two training domains"}
    for name,model in [("main",main),("blind",blind),("simple",simple)]:
        p=D/"reference"/(name+".json")
        if p.exists():check(load(p)==model,"library already locked")
        else:save(p,model)
    assert {r['domain'] for r in rows}==set(domains)
    tables=[]
    for i,g in enumerate(domains):
        for n in NAMES:
            col=[v for v in rows if v["domain"]==g]
            counts=score(stack([r["counts"][n] for r in col]))
            tables.append(dict(reference=i,domain=g,tool=n,n=len(col),**counts,
                               seconds=sum(v["cost"][n] for v in col)))
    csvout(D/"reference/validation.csv",tables)
    save(D/"reference/library.json",dict(validation_runs={k:sha(D/"studies"/k/"closed.json") for k in batches},
        groups=domains,profiles=main["profiles"],utility=main["utility"],ids=[r['id'] for r in rows]))
    print("reference",len(rows),domains,sha(D/"reference/main.json"))
def lock(name):
    from mcp_services.cross_scene.arms import inspect_row
    docs={kind:load(D/"reference"/(kind+".json")) for kind in ["main","blind","simple"]}
    doc=load(D/f"protocol/{name}.testinputs.json")
    check(not (D/"reference/choices.json").exists(),"already locked")
    rows={}
    for i,x in enumerate(doc["items"]):
        p=inspect_row(x)
        fv=describe(*p)
        r=dict(primary=choose(docs["main"],fv,NAMES),zero_shot=choose(docs["blind"],fv,NAMES),simple=choose(docs["simple"],fv,NAMES))
        rows[x["id"]]=r
        if (i+1)%256==0:print("committed choices",i+1,flush=True)
    save(D/"reference/choices.json",rows)
    print("frozen",len(rows),sha(D/"reference/choices.json"))
if __name__=="__main__":
    if sys.argv[1]=="calibration":calibration(sys.argv[2])
    if sys.argv[1]=="fit":fit(sys.argv[2:])
    if sys.argv[1]=="lock":lock(sys.argv[2])
