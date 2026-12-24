"""Build a native RSPi report and local evidence files only after live verification."""
from evidence import *
from score import write_table
from figure import render
import shutil,re

def pct(x):return f"{100*x:.3f}%"
def count(v):return f"{v:,.0f}" if int(v)==v else f"{v:,.1f}"
def errdelta(n):return f"少错 {n:,}" if n>=0 else f"多错 {-n:,}"
def interval(values,fmt=",.0f"):
    return " 至 ".join(format(x,fmt) for x in values)
def table(rows):
    out=["| 策略 | 额外复核 | 误报像素 | 漏检像素 | 总错误 | F1 | IoU |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for label,r in rows:
        vals=[label,count(r.get("reviews",0)),count(r["FP"]),count(r["FN"]),count(r["errors"]),pct(r["f1"]),pct(r["iou"])]
        out.append("| "+" | ".join(vals)+" |")
    return "\n".join(out)
def describe(batch):
    check(re.fullmatch("[a-f0-9]{16}",batch),"invalid batch id")
    folder=D/"live"/batch
    a=load(folder/"audit.json")
    r=load(D/"results.json")
    seal=frozen()
    check(a["batch"]==batch and a["freeze_sha256"]==digest(D/"freeze.json") and
          a["results_sha256"]==digest(D/"results.json"),"stale evidence")
    for file,h in a["inputs"].items():
        check(re.fullmatch(r"[0-9]{3}-(uncertain|fixed)-2\.json",file) and digest(folder/file)==h,"changed live evidence")
    n=len(a["parents"])
    full=n==128
    check(n in (4,128) and a["parents"]==list(range(1,n+1)),"unexpected evaluation set")
    d=a["difference"]
    f,u=[a["policies"][k] for k in ("fixed","uncertain")]
    ref,main=f["metrics"],u["metrics"]
    check(f["primary"]==u["primary"]==a["eligible"] and f["secondary"]==u["secondary"],"budget imbalance")
    m=r["metrics"]
    base=a["baseline"]
    msg=f"{n} 对母图，每组初检 {a['eligible']:,} 次、复核 {u['secondary']} 次。低置信选片比固定位置{errdelta(d['saved'])} 个像素，F1 变化 {d['f1pp']:+.3f} 个百分点。"
    title=("Scene C 全量对照" if full else "Scene C 小样本复跑")+f" · {n} 对母图 · {batch[-6:]}"
    rows=[("TinyCD 直出",base),("固定第 3、13 片",ref),("低置信优先",main)]
    if full:rows.extend([("面积优先",m["area_2"]),("全量复核",m["all"])])
    intro=("**等预算比较**　" if full else "**仅用于核验流程，不能代替完整实验。**　")+msg
    intro+=f"\n\n按误报和漏检像素等权计分。与固定位置相比，{d['better']} 幅改善，{d['tied']} 幅持平，{d['worse']} 幅变差。"
    intro+="\n\n"+table(rows)
    if full:
        intro+="\n\n主对照两组均重新推理。面积优先依据同一工作台的逐窗实测输出重放，全量复核直接使用全量候选。"
    finding=[dict(text=f"相对固定位置，误报变化 {d['delta_fp']:+,}，漏检变化 {d['delta_fn']:+,} 像素。",
                  status="observed",assets=["summary.csv"]),
             dict(text=f"两组合计核对 {a['mcp_total']:,} 次工具调用。选片或掩膜不一致 0 次。",
                  status="observed",assets=["timings.csv","audit.json"])]
    if full:
        finding.append(dict(text=f"逐母图配对重抽的 F1 差值 95% 区间为 {interval(d['scene']['f1pp'],'.3f')} 个百分点。",
                            status="inferred",assets=["evidence.json"]))
    methods=[
        "工作台登记的 LEVIR-CD 公开双期影像。每对 1024 × 1024 图分成 16 个原生 256 × 256 窗口，按行编号。",
        f"两组共用输入网格与质量检查。{a['total']-a['eligible']} 个窗口未通过，不计为无变化，不参加选片和精度计算。",
        "TinyCD 先检测每个有效窗口。固定组选验证集净纠错最多的第 3、13 片，不可用时顺延。自适应组按初检概率处于 [0.4, 0.6] 的像素数排序。每图最多选两片。",
        "入选窗口调用 SNUNet-C16，平均两个概率并取大于 0.5 的像素。两组复用工作台掩膜复核与像素统计。原模型及权重未改。"]
    limits=["仅适用于登记数据的原网格估计。未独立核验配准，不用于严格测量。",
            "本地确定性调度，未调用语言模型。历史探索曾使用这一测试集，本次属于同域复验。",
            "整体少错不能保证每幅图都改善。选择按错误像素等权评价，未赋予不同业务损失权重。"]
    if not full:limits.insert(0,"只跑了官方测试序号 1 至 4。小样本只能检查服务、预算和归档是否可用。")
    report=dict(title=title,summary=intro,findings=finding,methods=methods,limitations=limits,
           verification=f"批次 {batch}。每组先记录初检和选片，再调用复核模型。逐窗核对输入、调用顺序、预算与掩膜 SHA-256。两组的逐图耗时中位数分别为 {f['median_s']:.2f} 秒与 {u['median_s']:.2f} 秒，受并发负载影响。")
    evidence=dict(config=PIN,freeze=a["freeze_sha256"],batch=batch,reference="fixed_2",proposal="uncertain_2",
          dataset="LEVIR-CD test",numbers=a["parents"],reference_run=f,proposal_run=u,contrast=d,
          audit_sha256=digest(folder/"audit.json"),sealed_utc=seal["utc"])
    artifacts=["timings.csv","audit.json","summary.csv","evidence.json","comparison.png"]
    if full:
        evidence["study"]=r
        shutil.copyfile(D/"policies.csv",folder/"policies.csv")
        artifacts.append("policies.csv")
    save(folder/"evidence.json",evidence)
    write_table(folder/"summary.csv",[dict(策略=k,复核次数=v.get("reviews",0),TP=v["TP"],FP=v["FP"],
                FN=v["FN"],错误合计=v["errors"],F1=v["f1"],IoU=v["iou"]) for k,v in rows])
    render(folder/"comparison.png",r,a)
    save(folder/"publication.json",dict(report=report,batch=batch,count=n,message=msg,artifacts=artifacts,
         digests={k:digest(folder/k) for k in artifacts}))
    print(msg)
if __name__=="__main__":describe(sys.argv[1])
