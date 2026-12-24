"""Compare verified, untouched RGB inputs and native binary PNGs in the fresh panel."""
from browse_masks import D,LABELS,NAMES,require,checked,original,matrices,read
import confirm_math as mathpack
import numpy as np
import hashlib,json
from collections import Counter
C=D/"confirmation"
FILE=D/"复验逐图核验.html"
def show():
    dest=C/"fresh"
    records=mathpack.parse(dest)
    calls=mathpack.read(dest,"requests.csv")
    summary=read(dest/"results.json");ev=read(dest/"evidence.json")
    chosen=summary["primary"]["checks"][0]["best"]
    i=int(chosen.split("_")[1])-1
    roles=dict(agent="nextagent",original="nextbase",rules="nextcontrol")
    roots={arm:D/"panels"/ev["web"][m]["batch"] for arm,m in roles.items()}
    closed={}
    for arm,folder in roots.items():
        sig=ev["executions"][roles[arm]]["receipt"]
        closed[arm]=read(checked(folder/"closed.json",sig,folder))
    job=read("protocol/nextagent.job.json")
    entries=read(checked(D/"protocol/nextagent.entries.json",job["entries"],D/"protocol"))
    answers=read(checked(D/"protocol/nextagent.answers.json",job["evidence_key"],D/"protocol"))
    by={arm:{r["id"]:r for r in calls if r["arm"]==arm} for arm in roles}
    require(len(records)==len(entries)==len(answers)==966,"wrong number of inputs")
    require(all(list(v)==job["order"] for v in by.values()),"order changed")
    rows=[];counts=Counter()
    for at,k in enumerate(job["order"],1):
        entry=entries[k];truth=answers[k];side=truth["size"]
        label,y=original(truth["target"],truth["target_sha256"],D/"answers",side,True)
        controls=entry["controls"]
        idx=i//3 if side==256 else i%3
        best=controls[idx]
        sources=[original(entry["inputs"][v],entry["pins"][entry["inputs"][v]],D/"pool"/k,side) for v in ("before","after")]
        q=by["agent"][k]
        record=dict(id=k,i=at,q=entry["question"],pair=sources,side=side,goal=mathpack.SPLITS[truth["domain"]],
            task=truth["task"],src=truth["source"],positive=int(np.count_nonzero(y)),label=label,shared="agent" in records[k]["masks"],
            best=LABELS[best],fixed={},candidates=[LABELS[x] for x in q["candidates"].split(" | ") if x])
        for arm,letter in (("agent","a"),("original","b"),("rules","r")):
            r=by[arm][k]
            require(closed[arm]["receipts"][k]==r["receipt"] and r["question"]==record["q"],"evidence drift")
            v=read(checked(roots[arm]/"records"/(k+".json"),r["receipt"],roots[arm]/"records"))
            live=v["live"];deliveries=live["deliveries"]
            item=dict(match=r["correct_delivery"]=="True",auto=r["automatic"]=="True",detected=r["detected"],
                    status=r["status"],reason=r["reason"],tool=None,mask=None)
            if deliveries and "mask_label" in deliveries[0]["artifacts"]:
                tool=deliveries[0]["tool"]
                png=deliveries[0]["artifacts"]["mask_label"]
                src,mask=original(png,live["artifacts"][png],roots[arm]/"live"/k,side,True)
                m=matrices(mask,y)
                require(tool==r["selected"] and m==records[k]["masks"][arm],"mismatch in displayed prediction")
                item.update(tool=LABELS[tool],mask=[src,m])
                counts[arm]+=1
            else:require(arm not in records[k]["masks"],"missing output image")
            record[letter]=item
            if arm=="rules":
                for j,tool in enumerate(controls):
                    b=v["controls"][tool]
                    path=b["outputs"]["mask_label"]
                    src,mask=original(path,b["artifacts"][path],roots[arm]/"fixed"/tool/k,side,True)
                    m=matrices(mask,y)
                    tag=mathpack.BASE[j*3 if side==256 else j]
                    require(m==records[k]["masks"][tag],"incorrect fixed prediction")
                    record["fixed"][LABELS[tool]]=[src,m]
                    counts["fixed"]+=1
        require(tuple(record["fixed"][record["best"]][1])==records[k]["masks"][chosen],"wrong displayed reference")
        rows.append(record)
        if at%100==0:print("checked",at,flush=True)
    tasks={k:ev["web"][m]["task"] for k,m in roles.items()}
    payload=dict(rows=rows,compared=summary["primary"]["n"],reports=tasks)
    template=(D/"fresh_masks.template.html").read_text(encoding="utf-8")
    body=json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<",r"\u003c").replace("&",r"\u0026")
    html=template.replace("{{MASK_INDEX}}",body)
    require(template.count("{{MASK_INDEX}}")==1 and not any(x in html for x in ('/Users/','https://','http://','fetch(','<iframe')),"outgoing URL")
    require(counts["fixed"]==3544 and counts["agent"]==payload["compared"],"prediction count changed")
    FILE.write_text(html,encoding="utf8")
    log=dict(rows=len(rows),verified_pngs=3*len(rows)+sum(counts.values()),masks=dict(counts),reports=tasks,
             sha256=hashlib.sha256(FILE.read_bytes()).hexdigest())
    (C/"gallery-proof.json").write_text(json.dumps(log,ensure_ascii=False,indent=2)+"\n")
    print(log)
if __name__=="__main__":show()
