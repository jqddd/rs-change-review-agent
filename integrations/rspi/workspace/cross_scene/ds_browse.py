"""Add DeepSeek predictions to the authenticated local RSPi gallery. No remote data or image writes."""
from browse_masks import D,LABELS,require,checked,original,matrices,read
from collections import Counter
from pathlib import Path
import json,hashlib,sys
import confirm_math as cm
B=D/"deepseek"
H=D/"confirmation"
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def render(sample):
    folder=B/("sample100" if sample else "dsfresh")
    f=D/("小样本逐图核验.html" if sample else "DeepSeek逐图核验.html")
    name="DeepSeek · 前 100 条混合测试" if sample else "DeepSeek · 五类图像对照"
    prev=read(H/"gallery-proof.json")
    source=checked(D/"复验逐图核验.html",prev["sha256"],D).read_text()
    src=json.loads(source.split('id="records">')[1].split("</script>")[0])
    require(src["reports"]==prev["reports"] and len(src["rows"])==prev["rows"]==966,"Qwen gallery changed")
    job=read("protocol/dsfresh.job.json")
    entries=read(checked(D/"protocol/dsfresh.entries.json",job["entries"],D/"protocol"))
    truth=read(checked(D/"protocol/dsfresh.answers.json",job["evidence_key"],D/"protocol"))
    summary=read(folder/"results.json")
    counts={(v["id"],v["method"]):tuple(int(v[a]) for a in ("tp","fp","fn","tn")) for v in cm.read(folder,"counts.csv")}
    if sample:
        dslabel,checkname,n="deepseek","agent",100
        order=summary["order"];best=summary["main"]["checks"][0]["best"];common=summary["main"]["n"]
        records=cm.read(folder,"decisions.csv")
        decisions={v["id"]:v for v in records}
        batch=summary["batch"];label="批次 "+batch+" 的前 100 条"
    else:
        dslabel,checkname,n="agent","original",966
        meta=read(folder/"evidence.json")
        require(all(digest(folder/(k+".csv"))==meta[k] for k in ("requests","counts")),"DS counts changed")
        decisions={v["id"]:v for v in cm.read(folder,"requests.csv") if v["arm"]=="agent"}
        order=list(decisions);best=summary["primary"]["checks"][0]["best"];common=summary["primary"]["n"]
        batch=meta["web"]["dsfresh"]["batch"];label=meta["web"]["dsfresh"]["task"]
    base=D/"panels"/batch
    if not sample:
        closed=read(checked(base/"closed.json",meta["executions"]["dsfresh"]["receipt"],base))
    require(order==list(decisions)==job["order"][:n] and len(order)==n,"wrong screenshot support")
    idx=int(best.split("_")[1])-1
    rows=[];tally=Counter()
    for i,k in enumerate(order):
        row=src["rows"][i];e=entries[k];a=truth[k];v=decisions[k];side=a["size"]
        require(row["id"]==k and row["q"]==v["question"]==e["question"] and side==row["side"],"wrong image")
        labelpath,y=original(a["target"],a["target_sha256"],D/"answers",side,True)
        require(labelpath==row["label"] and int(y.sum())==row["positive"],"wrong ground truth")
        for photon,key in zip(row["pair"],("before","after"),strict=True):
            p=e["inputs"][key];require(photon==original(p,e["pins"][p],D/"pool"/k,side),"wrong scene")
        if sample:
            live=read(checked(base/"decisions"/(k+".json"),v["decision"],base/"decisions"))
        else:
            require(v["receipt"]==closed["receipts"][k],"DS receipt")
            live=read(checked(base/"records"/(k+".json"),v["receipt"],base/"records"))["live"]
        require(v["status"]==live["status"],"status drift")
        row["o"]=row["b"];row["b"]=row["a"]
        aux={"b":checkname,"r":"rules","o":"original" if sample else None}
        for letter,arm in aux.items():
            now=row[letter]["mask"]
            if arm is not None:
                require((now is not None)==((k,arm) in counts),"different coverage")
                if now:require(tuple(now[1])==counts[k,arm],"mismatched previous mask")
            if now:tally[dict(b="original",r="rules",o="qwen_base")[letter]]+=1
        q=dict(match=v["delivery" if sample else "correct_delivery"]=="True",auto=v["automatic"]=="True",
               detected=v["predicted" if sample else "detected"],reason=live["reason"],status=v["status"],mask=None,tool=None)
        row["a"]=q;row["shared"]=(k,dslabel) in counts
        row["candidates"]=[LABELS.get(x,x) for x in (live["precheck"] or [[]])[0]]
        if live["deliveries"] and "mask_label" in live["deliveries"][0]["artifacts"]:
            delivery=live["deliveries"][0];path=delivery["artifacts"]["mask_label"]
            rel,pred=original(path,live["artifacts"][path],base/"live"/k,side,True)
            result=matrices(pred,y);tool=delivery["tool"]
            require(result==counts[k,dslabel] and tool==v["selected"],"DS count mismatch")
            q.update(mask=[rel,result],tool=LABELS[tool])
            require(tuple(row["fixed"][q["tool"]][1])==result,"independent output mismatch")
            tally["agent"]+=1
        else:require(not row["shared"],"missing prediction")
        row["best"]=LABELS[e["controls"][idx//3 if side==256 else idx%3]]
        for j,tool in enumerate(e["controls"]):
            current=row["fixed"][LABELS[tool]]
            require(tuple(current[1])==counts[k,cm.BASE[j*3 if side==256 else j]],"fixed tool count drift")
            tally["fixed"]+=1
        require(tuple(row["fixed"][row["best"]][1])==counts[k,best],"different fixed setup")
        rows.append(row)
    refs=dict(agent=label,original=prev["reports"]["agent"],rules=prev["reports"]["rules"],qwen_base=prev["reports"]["original"])
    payload=dict(rows=rows,compared=common,reports=refs)
    require(tally["fixed"]==(375 if sample else 3544) and tally["agent"]==common,"mask totals")
    template=(D/"fresh_masks.template.html").read_text()
    changes={
        "独立复验 · 逐图核验":name,
        'href="独立复验.html">查看整体结果':'href="'+("deepseek/sample100/小样本实测.md" if sample else "DeepSeek与规则调度.md")+'">查看统计结果',
        "新调度交付情况":"DeepSeek 交付情况","原始 Agent":"本机 Qwen","固定关键词":"规则型 Agent","新调度 Agent":"DeepSeek",
        'value="r">规则型 Agent</option>':'value="r">规则型 Agent</option><option value="o">Qwen 原调度</option>',
        'other==="b"?"本机 Qwen":"规则型 Agent"':'({b:"本机 Qwen",r:"规则型 Agent",o:"Qwen 原调度"})[other]',
        '本页按工作台的真实顺序展示全部 966 对双期影像。':('这里只展示整批的前 100 条，后续整批包括这些样本。' if sample else '沿用已登记的 966 对图，所有请求均通过本机工作台。')+'DeepSeek 和本机 Qwen 都补充了产物说明与历史成绩。第三幅预测可切换规则型 Agent 或 Qwen 原调度。',
        '本机任务 ':'工作台记录 ',' 和 "+data.reports.rules+"。':'、"+data.reports.rules+" 和 "+data.reports.qwen_base+"。',
        '等待人工复核</option>':'等待人工复核</option><option value="gap">规则未按目标交付</option><option value="fixed">与尺寸固定模型不同</option>',
        'ok:x.a.match,bad:':'gap:!x.r.match,fixed:!!x.a.mask&&x.a.tool!==x.best,ok:x.a.match,bad:'
    }
    for a,b in changes.items():
        require(a in template,a)
        template=template.replace(a,b)
    body=json.dumps(payload,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<",r"\u003c").replace("&",r"\u0026")
    page=template.replace("{{MASK_INDEX}}",body)
    require(not any(x in page for x in ("/Users/","http:","https:","fetch(","<iframe","{{MASK_INDEX}}")),"external reference")
    f.write_text(page,encoding="utf8")
    log=dict(rows=n,masks=dict(tally),verified_pngs=3*n+sum(tally.values()),reports=refs,sha256=digest(f),source=prev["sha256"])
    (folder/"gallery-proof.json").write_text(json.dumps(log,indent=2,ensure_ascii=False)+"\n")
    print(name,n,log["verified_pngs"],dict(tally))
if __name__=="__main__":render("--sample" in sys.argv)
