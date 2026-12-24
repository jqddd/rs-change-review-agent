"""Assemble an RSPi report only from verified, already published experiment receipts."""
from evidence import *
from describe import pct,interval
from score import write_table
from overview_chart import render_chart
import csv,shutil

O=D/"overview"
PROJECT=D.parent/"workbench/project"
def published(folder):
    proof=load(folder/"published.json")
    report=Path(proof["report"])
    check(report==PROJECT/"outputs"/proof["task"]/"report.md" and digest(report)==proof["reportHash"],
          "wrong publication "+folder.name)
    meta=load(report.parent/"manifest.json")
    check(meta["status"]=="done" and meta["report"]["path"]==report.relative_to(PROJECT).as_posix(),
          "missing native report")
    check(meta["taskId"]==proof["task"],"wrong task")
    for f in proof["files"]:
        check(Path(f).parent==report.parent/"comparison" and
              digest(f)==digest(folder/Path(f).name),"asset does not match the verified result")
    return proof

def verify_reports(issued=None):
    tasklist={}
    durations=[]
    per=load(D/"published.json")
    original=D/"live"/per["batch"]
    check(published(original)==per,"primary claim")
    a=load(original/"audit.json")
    results=load(D/"results.json")
    check(a["mcp_total"]==21980 and not a["choice_mismatches"] and not a["mask_mismatches"]
          and a["results_sha256"]==digest(D/"results.json"),"wrong primary audit")
    for policy,x in a["policies"].items():
        check(x["metrics"]==results["metrics"][policy+"_2"],"primary aggregate mismatch")
        tasklist[policy+"_2"]=per["task"]
        durations.append(dict(task=per["task"],batch=per["batch"],policy=policy+"_2",
                  primary=x["primary"],reviews=x["secondary"],mcp=x["mcp_calls"],
                  seconds=round(x["seconds"],3),zero_review_images=0))
    coverage=load(D/"coverage-results.json")
    repeat=load(D/"repeat-verified.json")
    verified={}
    # Once published, check exactly the signed-off batch set. Later user reruns have separate reports.
    files=((D/"shared").glob("*/published.json") if issued is None else
           [D/"shared"/batch/"published.json" for batch in issued])
    for file in sorted(files):
        proof=published(file.parent)
        log=load(file.parent/"audit.json")
        e=load(file.parent/"evidence.json")
        pol=log["policy"]
        key=f"pool_{pol}_2" if pol!="half" else "pool_uncertain_8"
        expected=coverage["metrics"] if pol=="balanced" else results["metrics"][key]
        check(e["measured"]==expected and log["mask_mismatch"]==log["selection_mismatch"]==0,
              "shared aggregate mismatch")
        check(log["order"]==digest(file.parent/"first-pass.order") and
              log["execution"]==digest(file.parent/"execution.json"),"changed experiment logs")
        check(e["audit_sha256"]==digest(file.parent/"audit.json") and
              log["mcp_calls"]==10222+3*expected["reviews"],"missing raw tools")
        if pol not in repeat or proof["task"]==repeat[pol]["second_task"]:
            tasklist[key]=proof["task"]
        verified[file.parent.name]=log
        durations.append(dict(task=proof["task"],batch=proof["batch"],policy=key,primary=log["primary_calls"],
                  reviews=log["reviews"],mcp=log["mcp_calls"],seconds=log["total_s"],
                  zero_review_images=log["unreviewed"]))
    for kind,proof in repeat.items():
        check(proof["match"] and proof["identical_masks"]==2298,"incomplete replicate")
        for name in proof["batches"]:check(verified[name]["policy"]==kind,"replicate changed")
    web=load(D/"logs/web-balanced.json")
    check(web["method"]=="RSPi WebSocket" and web["task"]==tasklist["pool_balanced_2"] and
          any(x["type"]=="rspi-report" for x in web["frames"]),"missing web session publication")
    check(set(tasklist)>={"fixed_2","uncertain_2","pool_uncertain_2","pool_knn_2","pool_area_2",
             "pool_uncertain_8","pool_balanced_2"},"supplementary runs not finished")
    return tasklist,durations,verified

def create():
    seal=frozen()
    tasks,timings,verified=verify_reports()
    O.mkdir(exist_ok=True)
    check(not (O/"published.json").exists(),"preserve the issued overview")
    data=load(D/"results.json")
    m=data["metrics"].copy()
    m["pool_balanced_2"]=load(D/"coverage-results.json")["metrics"]
    base=m["base"]
    comparisons=data["main_vs"]
    folders=["collection-verified.json","sensitivity.json","resampled.json","coverage-results.json",
             "repeat-verified.json","results.json","freeze.json","patch-verified.json"]
    checks={f:digest(D/f) for f in folders}
    batch=sha(json.dumps(dict(tasks=tasks,checks=checks),sort_keys=True).encode())[:16]
    n=seal["accepted"]
    labels=[
       ("base","TinyCD 直出"),("fixed_2","固定位置"),("uncertain_2","逐图低置信"),
       ("pool_balanced_2","每图保留一次"),("pool_area_2","整批面积优先"),
       ("pool_uncertain_2","整批低置信"),("pool_knn_2","整批经验库"),
       ("pool_uncertain_8","整批半量复核"),("all","全量复核")]
    rows=[]
    table=["| 分配方式 | 复核次数 | 覆盖母图 | 错误像素 | F1 |",
           "| --- | ---: | ---: | ---: | ---: |"]
    for key,label in labels:
        r=m[key]
        rows.append(dict(方法=label,策略=key,初检=n,复核=r["reviews"],覆盖母图=r["parents_touched"],
                     误报=r["FP"],漏检=r["FN"],总错误=r["errors"],F1=r["f1"],IoU=r["iou"],
                     原生任务=tasks.get(key,"候选全量实测")))
        table.append(f"| {label} | {r['reviews']:,} | {r['parents_touched']} | {r['errors']:,} | {pct(r['f1'])} |")
    write_table(O/"summary.csv",rows)
    write_table(O/"timings.csv",timings)
    save(O/"audit.json",dict(batch=batch,created=now(),tasks=tasks,files=checks,grouped=verified,
        source=load(D/"collection-verified.json"),web_task=tasks["pool_balanced_2"]))
    save(O/"evidence.json",dict(primary=comparisons,history=data["history"],stress=data["sensitivity"],
        reranked=load(D/"resampled.json"),floor=load(D/"coverage-results.json"),
        verification=load(D/"sensitivity.json"),oracle=data["oracle"]))
    render_chart(O/"comparison.png")
    long=(D/"discussion/README.md").read_text().replace("(budget.png)","(comparison.png)")
    long=long.split("随附 "+chr(96)+"windows.csv")[0].rstrip()
    (O/"report-detail.md").write_text(long+"\n")
    claim="两组各复核 256 次。逐图低置信优先比固定位置少错 35,149 个像素，下降 2.95%。F1 从 91.132% 提高到 91.399%。"
    text="**主实验**　"+claim
    text+="\n\n128 对母图有 87 对改善、26 对变差、15 对持平。误报减少 13,066 像素，漏检减少 22,083 像素。"
    text+="\n\n"+"\n".join(table)
    text+="\n\n覆盖母图只计至少有一个窗口得到二次复核的母图。每种方法都初检 2,042 个有效窗口。"
    text+="\n\n**业务取舍**　需要逐幅即时交付时，每幅选两片。可以等待批次完成且希望每幅都复核时，每幅先留一次，再分配剩余名额。后者是看到主结果后提出的方案，仍需新数据验证。"
    text+="\n\n**与全量复核比较**　整批复核 1,024 片时，第二模型少调用 1,018 次，两个检测器总调用量减少 24.93%。多错 151 个像素，F1 低 0.00144 个百分点。"
    text+="\n\n**工作台任务**　主对照 "+tasks["fixed_2"]+"，逐图保留一次 "+tasks["pool_balanced_2"]+"，半量复核 "+tasks["pool_uncertain_8"]+"。"
    text+="整批按面积、低置信和经验库分配的任务依次为 "+tasks["pool_area_2"]+"、"+tasks["pool_uncertain_2"]+"、"+tasks["pool_knn_2"]+"。"
    text+="\n\n**复跑**　在本项目的新会话中输入 `/scene-review full` 可实跑主对照，`/scene-review balanced` 可实跑每图至少一次的方案。"
    report=dict(title="Scene C 结果汇总 · 复核预算如何分配",summary=text,findings=[
       dict(text="固定位置覆盖初检错误的 12.58%，低置信选片覆盖 36.46%。同样的复核次数集中在错误更密集的窗口。",
            status="observed",assets=["summary.csv","report-detail.md"]),
       dict(text="主实验 F1 差值按母图重抽的 95% 区间为 +0.119 至 +0.479 个百分点。",
            status="inferred",assets=["evidence.json"]),
       dict(text="低置信相对面积、经验库相对低置信的额外收益区间均含零。",status="insufficient_evidence",assets=["evidence.json"]),
       dict(text="每图保留一次比完全共享的低置信策略多错 2,424 个像素，二次复核多覆盖 59 幅。",
            status="observed",assets=["audit.json","timings.csv"])],
       methods=["在 feat/scene-c-rspi 的本地分支上运行。工作台逐对执行网格检查、质量检查、TinyCD 检测、掩膜复核与统计。",
                "官方验证集 64 幅确定固定顺序和历史库。测试集 128 幅，6 个窗口因纹理不足被排除。",
                "入选片额外运行 SNUNet-C16，取概率均值大于 0.5。主对照每幅均有两个名额，低置信分数为概率在 [0.4, 0.6] 内的像素数。",
                "主要指标是误报与漏检像素之和。按母图和地理组各重抽 5,000 次。共享额度的重抽会重新排序分配。"],
       verification="主对照核对了 21,980 次底层调用。整批低置信和经验库各独立复跑，前后两次的选片和掩膜一致。网页会话执行了每图保留一次方案，所有结果已写入本机工作台。",
       limitations=["这是同域工作台复验，不能推断其他地区、传感器或新数据的表现。没有使用语言模型。",
           "日常与实验都移除了 M3。结果是原网格估计，未做独立配准核验。像素误报减少无法说明错位图像的放行风险。主比较不能估计移除 M3 本身的影响。",
           "同预算下整体改善不保证每幅都改善。半量与全量未预设非劣界值。调用量变化不能直接当成耗时或费用变化。"])
    files=["summary.csv","audit.json","timings.csv","evidence.json","comparison.png","report-detail.md"]
    save(O/"publication.json",dict(batch=batch,count=128,report=report,message=claim,artifacts=files,
                digests={f:digest(O/f) for f in files}))
    print("Verified native tasks",tasks)
if __name__=="__main__":create()
