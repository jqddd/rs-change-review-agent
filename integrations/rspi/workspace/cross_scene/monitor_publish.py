"""Verified workbench report for the mixed monitoring job. No cloud calls."""
from monitor_score import *
import shutil
def save_publication(base,batch,message,points,methods,limits,artifacts,detail,verification,title):
    (base/"report-detail.md").write_text(detail,encoding="utf8")
    artifacts=[*artifacts,"report-detail.md"]
    payload=dict(title=title,summary=message,methods=methods,
            findings=[dict(status="observed",text=s,assets=["summary.csv","report-detail.md"]+
                     (["comparison.png"] if i==0 and "comparison.png" in artifacts else [])) for i,s in enumerate(points)],
            limitations=limits,verification=verification)
    save(base/"publication.json",dict(batch=batch,message=message,report=payload,artifacts=artifacts,digests={f:sha(base/f) for f in artifacts}))
def prepare_control(batch):
    arc=Archive(batch).verify()
    check(arc.mode=="rules" and arc.fixed,"control batch required")
    answers=arc.answers()
    rows,info,_=counters(arc,answers)
    base=arc.base/"report";base.mkdir(exist_ok=True)
    assert len(rows)==593 and sum(arc.fixed_counts.values())==2184
    evidence=arc.evidence()
    save(base/"evidence.json",evidence)
    save(base/"audit.json",dict(coverage=info,status=dict(arc.status),enqueued=arc.order))
    csvout(base/"summary.csv",rows)
    ok=evidence['totals']["fixed_verified"]
    count=info['total'];ver=info["correct_delivery"]
    msg=f'本机固定对照已封存。{count} 条混排请求，七个模型共核验 {ok:,} 次固定推理。'
    points=[f'五类需求来自六个数据源。相邻请求中有 {info["changes"]} 次切换任务，按相同顺序测试各流程。',
          f'固定关键词规则识别对了 {info["correct_task"]} 条任务，目标和产物均匹配 {ver} 条。人工复核单独统计。',
          f'每种输入规格固定一种模型可得到 12 个组合。256 像素图像有四种选择，512 像素图像有三种选择。']
    limits=["本报告只核对固定执行链与请求。两批输入和结果闭合之后才能用标签比较精度。","规则识别结果与本地语言模型结果分开统计。所有数据为公开样本，无独立几何核验。"]
    methods=["由 RSPi 逐条输入中文目标，固定关键词分流并在输入契约内调用工具。固定一组模型分别对同一批图像做独立推理。"]
    text=["# 变化监测固定对照",msg,*points,"## 可复查的运行记录","|固定模型|实际调用|","|---|---:|"]
    text.extend(f"|{NAMES[k]}|{n}|" for k,n in arc.fixed_counts.items())
    text.extend(["","## 边界",*limits,"",f"批次 \`{batch}\`"])
    save_publication(base,batch,msg,points,methods,limits,["summary.csv","evidence.json","audit.json"],
              "\n\n".join(text[:5])+"\n\n"+"\n".join(text[5:])+"\n",
              f"已核验输入、输出和独立权重，控制批次 {batch}。","遥感 Agent · 混合变化监测固定对照")
    print(msg,flush=True)

def fmtgap(x):
    return f"{x*100:+.2f} 个百分点"
def interval_text(a):
    return f'[{a["low"]*100:+.2f}, {a["high"]*100:+.2f}] 个百分点' if a.get("included",0) else "无定义"
def conclusions(data):
    m=data["summary"];a=m["agent"];fixed=m[data["primary"]];manual=m[data["manual"]]
    gap=data["gap"];ci=data["bootstrap"]["versus_reselected"]
    n=data["n"];total=data["coverage"]["total"]
    message=f'五类变化监测的共同样本为 {n}/{total}。Agent 宏 F1 为 {pct(a["macro_f1"])}，12 种尺寸固定组合中最好为 {pct(fixed["macro_f1"])}，差值 {fmtgap(gap)}。'
    notes=[f'最强尺寸固定组合依次为 {fixed["description"]}。按原始母图配对重抽 5,000 次，每次重新挑最强固定流程，差值的 95% 区间为 {interval_text(ci)}。',
       f'如果预先提供正确任务类别，较强的固定任务表宏 F1 为 {pct(manual["macro_f1"])}，Agent 与它相差 {fmtgap(a["macro_f1"]-manual["macro_f1"])}。',
       f'本机 Agent 的目标类型命中 {data["coverage"]["correct_task"]}/{total}，目标和产物同时匹配 {data["coverage"]["correct_delivery"]}/{total}，固定关键词流程后者为 {data["rule_coverage"]["correct_delivery"]}/{total}。',
       f'通过任务和输入检查后，{data["coverage"]["one"]} 条只有一个候选，{data["coverage"]["multi"]} 条仍有多个候选。模型调用节省与耗时分开报告。']
    return message,notes
def publish_comparison(batch,control):
    data=evaluate(batch,control)
    src=D/"metrics"/"monitoring"/batch
    folder=D/"panels"/batch/"report";folder.mkdir(exist_ok=True)
    msg,points=conclusions(data)
    check(len(data["missing"])==593-data["n"],"score denominator")
    limits=["在道路、综合地物、地类语义、林地、耕地五类中比较目标变化范围。未使用建筑单项结果。",
       "原始权重的完整训练成员及邻近地区重叠无法独立排除。语义分类另计。跨数据集混排不能证明在未知地区同样有效。",
       "任务约束、候选模型及本机规划共同贡献结果。不能把全部增益归因于语言模型。未调用独立配准。"]
    methods=["匿名图对和中文问题按冻结顺序进入真实工作台。每条请求独立进行本机意图识别、输入检查、工具调用和产物校验。",
       "分别累积各数据源的像素混淆计数。两组综合地物数据等权，之后五类等权。相同尺寸下的对照也单独保留。"]
    items=["summary.csv","audit.json","evidence.json","tasks.csv","timings.csv","selection.csv"]
    for key,name in [("summary.csv","totals.csv"),("tasks.csv","by_source.csv"),("selection.csv","decisions.csv"),("timings.csv","timings.csv"),("audit.json","metrics.json")]:
        shutil.copyfile(src/name,folder/key)
    save(folder/"evidence.json",dict(agent=data["agent"],control=data["fixed"],boot=data["bootstrap"]))
    text=["# 混合变化监测对照",msg,*points,"## 所有比较结果",
      "|策略|宏 F1|宏 IoU|同尺寸 256 F1|同尺寸 512 F1|误报像素|漏报像素|","|---|---:|---:|---:|---:|---:|---:|"]
    for name in ("agent",data["primary"],*TABLE,*VOTES,*[i for i in COMBOS if i!=data["primary"]]):
        r=data["summary"][name]
        text.append(f'|{r["description"]}|{pct(r["macro_f1"])}|{pct(r["macro_iou"])}|{pct(r["f1_256"])}|{pct(r["f1_512"])}|{r["fp"]:,}|{r["fn"]:,}|')
    text+=["","## 解释范围",*["- "+x for x in methods+limits],"",f"本机模型批次 \`{batch}\`，固定对照批次 \`{control}\`。"]
    save_publication(folder,batch,msg,points,methods,limits,items,"\n\n".join(text[:6])+"\n\n"+"\n".join(text[6:])+"\n",
              f'共检查 {data["verified_repeated_masks"]} 次独立重复推理与对应固定模型二值图的一致性。批次 {batch} 与 {control}。',"遥感 Agent · 跨任务变化监测比较")
    print(msg,flush=True)
if __name__=="__main__":
    if len(sys.argv)>2 and sys.argv[2]:publish_comparison(sys.argv[1],sys.argv[2])
    else:prepare_control(sys.argv[1])
