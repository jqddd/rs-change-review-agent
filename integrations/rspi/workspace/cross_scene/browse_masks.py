"""A local inspection index for the original PNGs. This never writes or modifies an image."""
from pathlib import Path
from collections import Counter
import hashlib,json,re
from PIL import Image
import numpy as np
import recount,selection_effect

D=Path(__file__).resolve().parent
OUTPUT=D/"逐图核验.html"
LABELS={"rs_bifa_sysu_detect_changes":"BiFA-SYSU","rs_changeformer_detect_mixed_changes":"ChangeFormer-DSIFN",
        "rs_mci_detect_roads":"MCI-Road","rs_forestchat_detect_forest_changes":"ForestChat",
        "rs_bifa_dsifn_detect_changes":"BiFA-DSIFN","rs_bifa_clcd_detect_changes":"BiFA-CLCD",
        "rs_mambascd_detect_semantic_changes":"MambaSCD-SECOND"}
NAMES={"road":"道路及桥梁","land256":"综合地物","land512":"综合地物","semantic":"地类语义","forest":"森林覆盖","crop":"耕地"}
require=recount.require
def read(f):
    return json.loads((D/f).read_bytes())
def checked(file,pin,parent):
    p=Path(file)
    require(p.resolve(strict=True)==p and p.is_relative_to(parent),"outside the run")
    require(hashlib.sha256(p.read_bytes()).hexdigest()==pin,"file digest mismatch")
    return p
def original(f,pin,parent,side,mask=False):
    path=checked(f,pin,parent)
    name=path.relative_to(D).as_posix()
    require(re.fullmatch(r"[A-Za-z0-9_./-]+\.png",name),"invalid PNG path")
    with Image.open(path) as im:
        require(im.format=="PNG" and im.size==(side,side),"invalid image")
        if mask:
            require(im.mode=="L","non-grayscale mask")
            pixels=np.asarray(im)
            require(pixels.max()<=1,"binary encoding")
            return name,pixels
        require(im.mode=="RGB","bad input channels")
        im.verify()
    return name
def matrices(pred,truth):
    # Direct combinatorial check different from the scorer's bin counts.
    t=int(np.count_nonzero((pred==1)&(truth==1)))
    f=int(np.count_nonzero((pred==1)&(truth==0)))
    n=int(np.count_nonzero((pred==0)&(truth==1)))
    return (t,f,n,int(pred.size)-t-f-n)
def build():
    pubs={mode:read(f"release/{mode}.json") for mode in ("control","mixed")}
    base=D/"metrics/monitoring"/pubs["mixed"]["batch"]
    found=read(base/"metrics.json")
    common=recount.readcounts(base/"counts.csv")
    require(len(common)==found["n"] and found["fixed"]["batch"]==pubs["control"]["batch"],"wrong paired runs")
    full=common
    if len(common)!=593:
        full=recount.readcounts(base/"worst_bound_counts.csv")
    require(len(full)==593 and set(common)<=set(full),"coverage changed")
    roots={mode:D/"panels"/v["batch"] for mode,v in pubs.items()}
    closed={}
    for mode,ref in (("control","fixed"),("mixed","agent")):
        p=roots[mode]
        closed[mode]=read(checked(p/"closed.json",found[ref]["receipt"],p))
        require(closed[mode]["batch"]==p.name,"closed batch mismatch")
    cfg=read("protocol/mixedlocal.job.json")
    a=read(checked(D/"protocol/mixedlocal.entries.json",cfg["entries"],D/"protocol"))
    truth=read(checked(D/"protocol/mixedlocal.answers.json",cfg["evidence_key"],D/"protocol"))
    agent=recount.read(base/"decisions.csv")
    rules=recount.read(base/"rules.csv")
    require([r["id"] for r in agent]==[r["id"] for r in rules]==cfg["order"],"ordering drift")
    rows=[]
    counted=Counter()
    for ix,(u,r) in enumerate(zip(agent,rules,strict=True),1):
        k=u["id"];e=a[k];g=truth[k];side=g["size"];d=g["domain"]
        require(d==u["domain"]==r["domain"] and k in full and e["question"]==u["question"],"unmatched record")
        maps=selection_effect.SMALL if side==256 else selection_effect.LARGE
        frames=[original(e["inputs"][f],e["pins"][e["inputs"][f]],D/"pool"/k,side) for f in ("before","after")]
        label,y=original(g["target"],g["target_sha256"],D/"answers",side,True)
        c={m:read(checked(p/f"records/{k}.json",closed[m]["receipts"][k],p/"records")) for m,p in roots.items()}
        require(all(rec["id"]==k for rec in c.values()),"wrong artifact key")
        fixed={}
        for tool,alias in maps.items():
            result=c["control"]["controls"][tool]
            path=result["outputs"]["mask_label"]
            src,pred=original(path,result["artifacts"][path],roots["control"]/"fixed"/tool/k,side,True)
            score=matrices(pred,y)
            require(score==full[k]["methods"][alias],"fixed count mismatch")
            fixed[LABELS[tool]]=[src,score]
            counted["fixed"]+=1
        live={}
        for mode,row in (("mixed",u),("control",r)):
            result=c[mode]["live"]
            require(closed[mode]["receipts"][k]==row["receipt"],"receipt substitution")
            slot=dict(match=row["correct_delivery"]=="True",auto=row["automatic"]=="True",
                      detected=row["detected"],status=row["status"],reason=row["reason"],tool=None,mask=None)
            ds=result["deliveries"]
            if ds and "mask_label" in ds[0]["artifacts"]:
                tool=ds[0]["tool"]
                path=ds[0]["artifacts"]["mask_label"]
                src,pred=original(path,result["artifacts"][path],roots[mode]/"live"/k,side,True)
                score=matrices(pred,y)
                slot.update(tool=LABELS[tool],mask=[src,score])
                require(row["selected"]==tool and score==fixed[LABELS[tool]][1],"wrong detector output")
                if mode=="mixed":
                    require(k in common and score==common[k]["methods"]["agent"],"bad common count")
                counted[mode]+=1
            else:
                require(row["binary_available"]=="False","missing mask")
                if mode=="mixed":require(k not in common,"missing recorded prediction")
            live[mode]=slot
        default=found["controls"][found["primary"]][int(side==512)]
        rows.append(dict(id=k,i=ix,src=u["source"],goal=NAMES[d],task=u["task"],q=u["question"],
            side=side,pair=frames,label=label,positive=int(np.count_nonzero(y)),fixed=fixed,best=LABELS[default],
            candidates=[LABELS.get(x,x) for x in u["candidates"].split(" | ") if x],a=live["mixed"],r=live["control"],
            shared=k in common))
        if ix%100==0:print("verified",ix,flush=True)
    require(counted["mixed"]==len(common) and counted["fixed"]==2184,"prediction inventory changed")
    data=dict(rows=rows,compared=len(common),reports={m:v["task"] for m,v in pubs.items()})
    template=(D/"mask_viewer.template.html").read_text(encoding="utf8")
    require(template.count("{{MASK_INDEX}}")==1,"wrong template")
    records=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<",r"\u003c").replace("&",r"\u0026")
    html=template.replace("{{MASK_INDEX}}",records)
    require(not any(t in html for t in ("/Users/","https://","http://","fetch(","<iframe","XMLHttpRequest")),"outgoing resource or private path")
    OUTPUT.write_text(html,encoding="utf8")
    log=dict(rows=len(rows),verified_pngs=3*len(rows)+sum(counted.values()),masks=dict(counted),reports=data["reports"],
             sha256=hashlib.sha256(OUTPUT.read_bytes()).hexdigest())
    (D/"metrics/gallery.json").write_text(json.dumps(log,ensure_ascii=False,indent=2)+"\n")
    print(log)
if __name__=="__main__":build()
