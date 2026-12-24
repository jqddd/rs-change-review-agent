"""Write the Chinese research summary using closed, independently checked RSPi runs."""
from monitor_publish import save_publication,fmtgap,interval_text
from monitor_score import *
from verify_mixed import check_workbench
from paper_chart import render_figure
from diagnostics import missions
from report import GROUP, STATE
import recount,shutil,selection_effect
FOLDER=D/"metrics/report"
ORDER=("check","all","control","mixed","sensors","sensorcheck","generic")
ORIGIN={"road":"RB-SCD 预览","land256":"SYSU-CD","land512":"DSIFN-CD","semantic":"SECOND","forest":"JL1-CD-Trees","crop":"CLCD"}
TAG={"road":"道路及桥梁","land256":"综合地物","land512":"综合地物","semantic":"地类语义","forest":"森林覆盖","crop":"耕地"}
def sign(v):return f"{v*100:+.2f}" if abs(v)>.00005 else "0.00"
def delta(v):return sign(v)+" 个百分点"
def number(n):return f"{int(n):,}"
def ratio(a,b):return f"{a}/{b}（{pct(a/b) if b else '—'}）"
def table(head,body):
    def row(v):return "| "+" | ".join(str(k).replace("|","／").replace("\n"," ") for k in v)+" |"
    return "\n".join([row(head),row(["---"]*len(head)),*(row(v) for v in body)])
def unroll(data):
    return [[str(v) if v is not None else "—" for v in r.values()] for r in data]
def colloquial(seconds):
    minutes,sec=divmod(round(seconds),60);hr,mn=divmod(minutes,60)
    return (f"{hr} 小时 " if hr else "")+f"{mn} 分 {sec} 秒"
def get_bundle():
    proof=check_workbench(list(ORDER))
    base=D/"metrics/monitoring"/proof["mixed"]["batch"]
    main=load(base/"metrics.json")
    support=load(D/"metrics/input-audit.json")
    provenance=load(D/"metrics/sources.json")
    revision=load(D/"metrics/deployment.json")
    check(provenance["n"]==support["n"]==593 and support["distinct_allow_reversal"]==593,"source verification")
    check(main["source"]==sha(D/"monitor_score.py") and main["recount"]==sha(D/"monitor_audit.py"),"primary evaluator drift")
    independent=load(base/"independent.json")
    check(independent==recount.audit(base,5000),"independent summary changed")
    review=load(base/"review.json");scale=load(base/"scale.json")
    check(review["source"]==sha(D/"diagnostics.py") and review["policy"]==sha(D/"recovery_policy.py"),"replay code drift")
    ranking=selection_effect.analyze(base)
    check(ranking["multi"]==main["coverage"]["multi"] and ranking["shared"]==main["n"] and
        abs(ranking["total_gap"]-main["gap"])<1e-12,"inconsistent selection reconstruction")
    intent,cases=missions()
    extra={mode:load(D/"panels"/proof[mode]["batch"]/"report/audit.json") for mode in ("generic","sensors","sensorcheck")}
    check(extra["generic"]["linked"]==proof["mixed"]["batch"],"generic parent mismatch")
    check(extra["sensors"]["decisions"]["total"]==494,"missing sensor requests")
    pool=load(D/"metrics/combined/results.json")
    check(pool["protocol"]==sha(D/"protocol/SENSORS.md") and all(pool["workbench"][m]==proof[m] for m in pool["workbench"]),"supplementary evidence drift")
    preliminary=D/"metrics/paired-sensors.json"
    if preliminary.exists():
        verified=load(preliminary)
        check(verified["sensor"]==pool["sensor"] and verified["pairs"]==pool["mask_comparison"],"sensor recount drift")
    return dict(web=proof,main=main,support=support,provenance=provenance,deployment=revision,recount=independent,pool=pool,
                review=review,scale=scale,ranking=ranking,intent=intent,cases=cases,**extra)
def coverage_line(title,q):
    n=q["total"]
    return [title,n,q["correct_task"],q["correct_delivery"],q["automatic"],q["binary_available"],
            q["has_product"]-q["correct_delivery"],n-q["has_product"]]
def describe_head(bundle):
    h=bundle["main"];a=h["summary"]["agent"];f=h["summary"][h["primary"]];o=h["summary"][h["manual"]]
    ci=h["bootstrap"]["versus_reselected"]
    x=h["coverage"];b=h["rule_coverage"];worst=h["worst_case"]
    outcome="提高" if h["gap"]>=0 else "降低"
    memo=f'同一批 593 对混合影像，{h["n"]} 对可直接比较。Agent 的五类宏 F1 为 {pct(a["macro_f1"])}，最强尺寸固定组合为 {pct(f["macro_f1"])}，{outcome} {abs(h["gap"])*100:.2f} 个百分点。'
    facts=[
      f'固定流程在 256 和 512 像素输入上分别使用 {f["description"].replace(" / "," 和 ")}。配对重抽 5,000 次并每次重新选优，差值的 95% 区间为 {interval_text(ci)}。',
      f'若固定表事先拿到正确任务类别，宏 F1 为 {pct(o["macro_f1"])}，Agent 与它相差 {delta(a["macro_f1"]-o["macro_f1"])}。',
      f'按目标交付 {x["correct_delivery"]}/593，自动完成 {x["automatic"]}/593，关键词流程按目标交付 {b["correct_delivery"]}/593。{x["multi"]} 条有多个可选工具，{x["one"]} 条只有一个。',
      f'对 {len(h["missing"])} 个缺失结果把每个像素都计错时，相对全部样本上的最强尺寸固定组合，差值为 {delta(worst["gap"])}。' if h["missing"] else '两组均有完整二值掩膜，所有图对均进入主指标。']
    return memo,facts
def baseline_rows(h):
    order=["agent",*sorted(COMBOS,key=lambda m:-h["summary"][m]["macro_f1"]),*TABLE,*VOTES]
    rows=[]
    for name in order:
        m=h["summary"][name]
        rows.append(dict(方案=name,工具或策略=m["description"],宏F1=pct(m["macro_f1"]),宏IoU=pct(m["macro_iou"]),
               合并像素F1=pct(m["micro_f1"]),误报像素=m["fp"],漏报像素=m["fn"],相对最强尺寸固定组合差值_百分点=sign(m["macro_f1"]-h["summary"][h["primary"]]["macro_f1"])))
    return rows
def describe_sources(bundle):
    h=bundle["main"];source=h["by_source"]
    arm={v["domain"]:v for v in h["coverage"]["by_domain"]}
    records=[]
    for k in MAIN:
        info=arm[k]
        data={m["method"]:m for m in source if m["domain"]==k}
        a=data["agent"];f=data[h["primary"]];manual=data[h["manual"]]
        records.append(dict(目标=TAG[k],来源=ORIGIN[k],全部=info["n"],共同评分=a["n"],按目标交付=info["delivered"],
            多候选=info["multiple"],Agent前景F1=pct(a["f1"]),尺寸固定前景F1=pct(f["f1"]),差值_百分点=sign(a["f1"]-f["f1"]),给定任务表F1=pct(manual["f1"])))
    return records
def delivery_state(r,which):
    if r[which+"_delivery"]:
        return "自动完成" if r[which+"_auto"] else "已交付，待复核"
    if r[which+"_actual"]:
        return "任务选错" if r[which+"_goal"]!=r["task"] else "输出要求未完全匹配"
    return STATE.get(r[which+"_status"],r[which+"_status"])
def describe_tasks(bundle):
    def render(r):
        task=r["task"]
        requests=[z for z in bundle["cases"] if z["task"]==task and z["group"]=="transfer"]
        return dict(编号=task,目标=r["name"],输入=r["source"],本机模型=delivery_state(r,"agent"),
                 关键词=delivery_state(r,"rules"),换问法后=delivery_state(requests[0],"agent") if requests else "未设置",
                 本机实际工具=r["selected"] if r["selected"] else "—")
    return [render(r) for r in sorted(bundle["cases"],key=lambda v:v["task"]) if r["group"]=="primary"]
def sensor_rows(bundle):
    rows=[]
    for v in bundle["sensors"]["details"]["groups"]:
        rows.append(dict(任务=v["name"],数据=v["source"],请求=v["n"],按目标交付=v["delivered"],自动完成=v["automatic"],
                 实际评分=v["scored"],含正类的评分样本=v["positive_samples"],交集像素=v["scored_pixels"],
                 精确率=pct(v["precision"]),召回率=pct(v["recall"]),前景F1=pct(v["f1"]),前景IoU=pct(v["iou"])))
    return rows
def diagnose_verdict(h):
    low=h["bootstrap"]["versus_reselected"]["low"]
    strong=h["summary"][h["manual"]]["macro_f1"];agent=h["summary"]["agent"]["macro_f1"]
    if h["gap"]>0:
        headline="在这批请求里，按用户目标分流提高了变化范围的宏 F1。"
        if low is None or low<=0:headline+="抽样区间仍含零，优势存在不确定性。"
    else:headline="本批次未观察到相对最强尺寸固定策略的宏 F1 提升。"
    if h["missing"] and h["worst_case"]["gap"]<=0<h["gap"]:
        headline+="共同样本上的提高在最不利的缺失假设下无法保持。"
    elif h["missing"] and h["worst_case"]["gap"]>0:
        headline+="即使将未交付样本的全部像素计错，差值仍为正。"
    if agent+1e-9<strong:headline+="人工预先给定正确类型的固定表仍更准。"
    elif abs(agent-strong)<1e-9:headline+="在共同样本上与给定任务的固定表持平。"
    else:headline+="共同样本的分数高于给定任务的固定表，仍需独立地区复核。"
    return headline
def select_details(base):
    aa=recount.read(base/"decisions.csv");rr=recount.read(base/"rules.csv")
    pp=recount.read(base/"replay-decisions.csv")
    out=[]
    for a,b,t in zip(aa,rr,pp,strict=True):
        check(a["id"]==b["id"]==t["id"],"mispaired decisions")
        out.append(dict(序号=a["order"],样本号=a["id"],所需目标=a["task"],来源=a["source"],需求=a["question"],识别=a["detected"],
                   候选数=a["eligible"],选择的工具=a["selected"],状态=STATE.get(a["status"],a["status"]),
                   按目标交付="是" if a["correct_delivery"]=="True" else "否",关键词识别=b["detected"],关键词执行=b["selected"],
                   关键词按目标交付="是" if b["correct_delivery"]=="True" else "否",补充重放触发=t["action"],
                   规划秒=a["plan_seconds"],工具秒=a["rpc_seconds"],回执摘要=a["receipt"]))
    return out

def narrative(z,tables):
    h=z["main"];m=h["summary"];re=z["recount"]
    x=h["coverage"];y=h["rule_coverage"];r=h["rule_support"]
    fb=z["review"]["replay"];questions=z["review"]["question"]
    ag=m["agent"];fixed=m[h["primary"]];known=m[h["manual"]];vote=m[h["vote"]]
    c=h["bootstrap"]
    g=z["generic"];v=g["details"]["common"]
    rank=z["ranking"];used=rank["common_choices"]
    memo,points=describe_head(z)
    sl=[f"# 混合变化监测中，按目标选模能带来多少收益？",memo,"**"+diagnose_verdict(h)+"**",
      "![混合任务的五类 F1 对比](comparison.png)",
      "## 1　怎样理解这项比较",
      "主实验从工作台接收用户问题和双期影像开始，经过意图判断、输入检查、候选筛选、真实模型推理和文件核验，到结果入库。"
      "任务的含义由用户需求给出。道路、林地、耕地、综合地物、地类语义的正类定义各不相同，比较的问题是结果是否覆盖用户要求的范围。"
      "所有策略在同一标签上评分，专用网络的参数和阈值保持原样。",
      f'共 593 对图、6 个来源、344 个母图编号，逐条混排，切换目标 {x["changes"]} 次。每条请求单独调用本机 Qwen，不复用回答。'
      '意图判断阶段看到的是中文问题和两个输入字段名。6 种说法覆盖每一类目标，一共 30 种说法。没有向模型提供数据集名、任务答案、标签、文件路径、测试成绩或推荐模型。'
      '有多个候选时再根据能力描述和无标签影像特征选择。候选的名称可能包含其自身的训练来源。',
      f'输入条件和任务共同决定候选。另一次选择只发生在多个可用工具并存时。本批有 **{x["multi"]}** 条满足这一条件，{x["one"]} 条只有一个候选，{x["none"]} 条没有候选或已提前停止。'
      '因此总收益包含识别需求和按输入分流的贡献，不能全部归于语言模型在多种网络之间排序。',
      "## 2　与哪些固定流程相比",
      "每种尺寸固定一个模型，相同尺寸的所有图像都使用它。256 像素输入兼容四个候选，512 像素输入兼容三个候选。把它们组合成 12 种方案，给固定流程事后择优的机会。"
      "已知任务的固定表额外拿到正确任务类别。它在 256 综合地物上使用 BiFA-SYSU 或 ChangeFormer-DSIFN，其他位置固定对应的专用模型。"
      "这两种对照回答不同的研究问题。固定关键词基线与 Agent 一样接收自然语言。",
      table(["对照","共同样本宏 F1","与 Agent 相差的百分点¹","宏 IoU","合并像素 F1"],
          [[n,pct(b["macro_f1"]),sign(ag["macro_f1"]-b["macro_f1"]),pct(b["macro_iou"]),pct(b["micro_f1"])]
           for n,b in [("Agent",ag),("最强尺寸固定组合",fixed),("给定任务的较强固定表",known),("两种投票中较强者",vote)]]),
      "¹ 差值一律用 Agent 减去对照。宏 F1 按数据源累积像素混淆计数。综合地物的两个来源等权平均，再对 5 类目标等权平均。合并像素 F1 另将全部像素直接相加，权重更多落在大图与大变化区域。",
      points[0]+points[1],
      f'相对给定任务固定表的 95% 配对差值区间为 {interval_text(c["versus_reselected_table"])}。固定投票取表现较强的“{vote["description"]}”，Agent 与它相差 {delta(ag["macro_f1"]-vote["macro_f1"])}。'
      '各组合均只使用真实模型的输出，无逐图挑选最优答案的步骤。',
      f'共同样本中 Agent 的误报像素 {number(ag["fp"])}、漏报像素 {number(ag["fn"])}，对应尺寸固定流程为 {number(fixed["fp"])} 和 {number(fixed["fn"])}。'
      '像素误报仅针对这些公开标签，无法由此推断几何配准的误放风险。',
      "### 收益来自任务分流还是逐图挑选模型",
      f'这里固定首轮任务判断和候选集合，只在 BiFA-SYSU 和 ChangeFormer-DSIFN 同时可用时更换最后一步选择。'
      f'共有 {rank["two_options"]} 条符合该条件，其中 {rank["swapped_set"]} 条进入主比较。实际选择 BiFA-SYSU {used.get(BIFA,0)} 次，ChangeFormer-DSIFN {used.get(CF,0)} 次。'
      '其余请求和漏答状态完全保留。',
      table(["保留原任务判断后，双候选时如何处理","五类共同样本宏 F1"],
            [["统一使用 BiFA-SYSU",pct(rank["always_bifa"])],["统一使用 ChangeFormer-DSIFN",pct(rank["always_cf"])],["按工作台实际选择",pct(rank["agent"])]]),
      f'固定在双候选中使用整批表现较好的一款时，任务分流相对最强尺寸固定组合相差 {delta(rank["first_stage_gap"])}。'
      f'再允许工作台逐条选择，相对这款固定工具的差值为 {delta(rank["ranking_gap"])}。两段相加为 {delta(rank["total_gap"])}。'
      '这项补充分析在主批次开始后加入，基于已核验的单模型输出重算，未重新运行两轮工作台，也不能据此推断替换语言模型的独立因果效应。',
      "## 3　漏答、错误交付和自动完成",
      table(["方式","请求","任务识别正确","目标与成果匹配","其中自动完成","有二值图","有产物但不完全匹配","无产物"],
        [coverage_line("本机 Agent",x),coverage_line("固定关键词",y)]),
      f'按目标交付时，任务编号、操作、所需输出和已核验文件必须同时匹配。自动完成还要求系统没有提示复核。'
      f'关键词和 Agent 共同有二值图的 {r["n"]} 对上，两者宏 F1 分别为 {pct(r.get("rule"))} 和 {pct(r.get("agent"))}。'
      '选错目标时，若已经交付同网格掩膜，仍按原目标真值评分。全零预测保留。没有结果的样本不作无变化处理。',
      points[3]+f'全体 593 对的极端下界为 {pct(h["worst_case"]["agent"]["macro_f1"])}，对应最强固定组合为 {pct(h["worst_case"]["agent"]["macro_f1"]-h["worst_case"]["gap"])}。这是假设性边界。',
      f'按 30 种问法等权，Agent 的按目标交付率为 {pct(questions["agent"]["equal_question_delivery"])}，固定关键词为 {pct(questions["rules"]["equal_question_delivery"])}。'
      '图像数量不等于独立语言问题的数量。每个来源内按母图配对重抽的区间不包含新地区和新问法的不确定性。',
      "## 4　各个来源和稳健性",
      table(list(tables["quality.csv"][0]),unroll(tables["quality.csv"])),
      "每行都使用全体样本上胜出的同一固定组合。地类语义主指标只评判变化区域，前后地类和转移输出单独核验。"
      "林地用 83 张母图切出 332 个原位窗口，重抽时同一母图的四块同进同出。道路数据是 25 对公开预览图。CLCD 使用原项目的切块还原顺序。"
      "本组不含建筑单项数据。",
      "### 更换目标权重或输入尺寸",
      "每一行都重新选择固定流程，负值表示相应条件下固定流程得分更高。"]
    names={"macro":"五类等权","micro":"全部像素合并","size_256":"仅 256 像素，三类等权","size_512":"仅 512 像素，三类等权","source":"六来源等权"}
    rows=[]
    for v1 in re["checks"]:
        label=names.get(v1["test"],v1["test"].replace("omit_","去掉"))
        name=v1["winner"]
        if v1["test"].startswith("size_"):
            size=int(v1["test"][-3:]);name=NAMES[COMBOS[name][int(size==512)]]
        rows.append([label,pct(v1["agent"]),pct(v1["value"]),sign(v1["gap"]),name])
    sl+=[table(["条件","Agent","最强尺寸固定","差值（百分点）","固定方案"],rows)]
    finer=[v1 for v1 in re["checks"] if v1["test"].startswith("omit_")]
    sl+=[f'每次去掉一种目标重算，{sum(d["gap"]>0 for d in finer)}/5 个条件下 Agent 得分更高。完整的固定方案映射列于文末。']
    if z.get("scale"):
        sc=z["scale"]["results"]["ForestChat"]
        sl+=[f'同一批林地母图，ForestChat 在原位窗口上的 F1 为 {pct(sc["native"])}，在 83 张整幅缩小后的图上为 {pct(sc["scaled"])}。'
             '缩放同时改变了地面采样尺度和上下文，不能据此替换主数据或将差值归因于路由。']
    sl+=["## 5　去掉用户对目标的说明",
       "在同一顺序上重新执行，全部使用同一句问题。",
       "> 请比较这两期图像，用一张二值掩膜标出所有地表变化的范围，不需要地物类别。",
       f'通用问题共产生 {g["details"]["binary"]}/593 张同网格二值图。在有两种结果的 {v["n"]} 对上，具体问题与原目标的宏 F1 为 {pct(v["specific"])}，通用问题与原目标标签的重合度为 {pct(v["generic"])}。'
       '综合地物以外的来源只标注特定类别，无法用这组重合度推断场景中所有变化的精度。',
       table(["来源","共同图对","具体目标 F1","通用问题与原标签重合度","两次同一工具"],
             [[ORIGIN[r["domain"]],r["common"],pct(r["specific"]),pct(r["generic"]),r["same_tool"]] for r in g["details"]["groups"]]),
       "该对照衡量用户提供具体目标的作用。没有独立视觉分类器从一对像素中推断用户究竟关心道路还是农田。",
       "## 6　其他传感器能否执行",
       f'另有 {z["sensors"]["decisions"]["total"]} 条带标注的请求，跨任务切换 {z["sensors"]["decisions"]["changes"]} 次。下表按各自的输入契约计分，只合并真值和模型输出都有效的像素。'
       '不同任务标签定义不同，不并入主指标。',
       table(list(tables["tasks.csv"][0]),unroll(tables["tasks.csv"]))]
    area=z["sensors"]["details"]["hls_split"]
    sl+=[f'火烧测试的 120 个样本编号均与训练和验证划分互斥。其中 {area["different_tiles"]["n"]} 景的地理瓦片编号未出现在训练清单中，F1 为 {pct(area["different_tiles"]["f1"])}。'
          f'另有 {area["shared_tiles"]["n"]} 景来自训练清单里出现过的瓦片，F1 为 {pct(area["shared_tiles"]["f1"])}。'
          '城市多光谱窗口分布在十个城市。雷达洪水取首个测试分片的可用前缀。四个滑坡窗口均来自同一事件，独立事件证据有限。']
    return sl

def discussion(z,tables):
    h=z["main"];x=h["coverage"];b=h["rule_coverage"];r=z["review"]["replay"];g=z["pool"]
    at=z["intent"]["all"];bt=z["intent"]["check"];rt=z["intent"]["replay"]
    scope=g["combined"];aa=scope["correct_delivery"];p=g["mask_comparison"]
    held=[]
    for subset,name in (("rgb","双期 RGB"),("sensor","多传感器扩展"),("combined","两批合计")):
        o=g[subset];s=o["correct_delivery"]
        held.append([name,o["requests"],o["goals"],o["questions"],s["agent"]["n"],s["rules"]["n"],s["only_agent"],s["only_rules"]])
    text=["## 7　九类目标的交付情况",
        "把主实验与多传感器扩展的请求合在一起，只比较用户要求是否得到满足。两批分别混排。关键词和 Agent 均经过真实工作台，有问题但没有输出时保留在分母中。",
        table(["批次","请求","目标","问法","Agent 匹配","关键词匹配","仅 Agent 成功","仅关键词成功"],held),
        table(["交付率口径","Agent","关键词","差值（百分点）"],
          [[name,pct(aa["agent"][k]),pct(aa["rules"][k]),sign(aa["agent"][k]-aa["rules"][k])] for k,name in
              (("by_request","逐请求"),("by_task","九类等权"),("by_question","每种问法等权"))]),
        f'多传感器中，两边同一模型且共同符合要求的 {p["same"]} 对结果里，{p["identical"]} 对逐像素一致。'
        '该项补充对照在观察到头几条波段识别问题后增加。因而要把它和预设主判据分开解读。',
        table(["多传感器目标","Agent 匹配","关键词匹配","共同评分","共同像素 Agent F1","共同像素关键词 F1"],
          [[TASKS[t],v["correct_delivery"]["agent"]["n"],v["correct_delivery"]["rules"]["n"],p["groups"][d]["n"],
          pct(p["groups"][d]["agent"]["f1"]),pct(p["groups"][d]["rules"]["f1"])]
          for d,t in (("flood","T08"),("burn","T09"),("slide","T10"),("urban","T14")) for v in [g["by_task"][t]]]),
        "## 8　18 类功能验收",
        "该批次用于检查能否走完请求到产物的链路。部分输入缺少可验证的像素真值，换问法也会复用原图，不能把它解释为 18 类的平均检测精度。",
        table(["分组","请求数","Agent 按目标交付","关键词按目标交付","Agent 自动完成","关键词自动完成"],
          [[GROUP[k],at["groups"][k]["n"],at["groups"][k]["correct_delivery"],bt["groups"][k]["correct_delivery"],
            at["groups"][k]["success"],bt["groups"][k]["success"]] for k in ("primary","transfer","extension")]),
        table(list(tables["coverage.csv"][0]),unroll(tables["coverage.csv"])),
        f'本机模型识别出 {at["facts"]["task_hit"]}/18 个主任务类型，操作和输出要求也同时正确的有 {at["facts"]["exact_intent"]} 条。'
        '标准问法下关键词占优，换问法后本机模型占优。37 条非反例请求中，两者均有 27 条严格符合要求。'
        '这组小样本没有给出整体交付率优势。',
        '地类转换被选成耕地变化，虽然产生了掩膜，但没有两期地类和转移图。另一条高光谱改写请求确实得到了变化向量幅度，但规划字段没有声明对应的输出要求，因此按预设严格判据也没有计作完全正确。'
        '其余常见问题包括把普通耕地范围判成需要概率产品、把十三波段城区观测理解为高光谱，以及给开放类别任务选择无效的操作。',
        f'6 条反例中，Agent 和关键词分别有 {at["facts"]["guard_stop"]} 和 {bt["facts"]["guard_stop"]} 条按预期状态停止。'
        f'实际交付了不应产生的结果分别为 {at["facts"]["guard_inference"]} 和 {bt["facts"]["guard_inference"]} 条。样本太少，不能据此承诺零风险。',
        "## 9　如果只给失败请求一次重试机会",
        "这是看过 43 条验收记录后设计的探索性调度重放。第一次没有调用检测器、没有交付、两条路径同意目标且原操作与输入不兼容时，"
        "允许使用已运行过的关键词流程处理普通耕地范围或明确要求全图自动提取的请求。保留所有已交付的错误和不支持状态。"
        "未改动原检测算法，也没有将重放写回默认流程或主结果。",
        f'在 18 条主请求中，重放把严格交付从 {at["facts"]["verified_primary"]} 条变为 {rt["groups"]["primary"]["correct_delivery"]} 条。'
        f'在 593 条混排中，触发 {r["triggers"]} 次，补回 {r["recovered"]} 条，新增不符合目标的交付 {r["wrong_retry"]} 条。'
        f'主批次若按此组合，按目标交付 {r["delivered"]}/593，需增加 {r["new_rpc"]} 次底层工具调用。',
        f'重放有 {r["size"]} 个同网格结果，宏 F1 为 {pct(r["agent"]["macro_f1"])}，与相同样本上的最强尺寸固定组合相差 {delta(r["gap"])}。'
        f'全部缺失像素计错时的差值为 {delta(r["bound_gap"])}。两种策略的有效样本量可能不同，不能用两次宏 F1 直接相减解释重试增益。',
        "## 10　成本与运行证据"]
    times={t["tool"]:t["seconds"] for t in h["timing"] if t["role"]=="matched-independent-control"}
    picked=sum(times[t] for t in COMBOS[h["primary"]]);all_calls=sum(h["fixed"]["fixed"].values())
    text+=[table(["策略","检测器调用","工具或推理耗时","另计规划耗时","实测请求段总时长"],
           [["Agent",x["model_calls"],colloquial(x["rpc_seconds"]),colloquial(x["plan_seconds"]),colloquial(h["agent"]["live_seconds"])],
            ["固定关键词",b["model_calls"],colloquial(b["rpc_seconds"]),colloquial(b["plan_seconds"]),colloquial(h["fixed"]["live_seconds"])],
            ["最强尺寸固定组合",593,colloquial(picked),"无","未单独计时"],
            ["全部模型输出",all_calls,colloquial(sum(times.values())),"无","按工具计时"]]),
          "前两行的工具时间包含预检，后两行使用固定模型逐次调用的计时之和。不同批次的本机负载、首次载入和缓存不同。"
          "固定组合每对图只需一次检测。全模型投票要得到全部候选的输出。少调用模型不等于端到端更快。",
          f'核验 {h["verified_repeated_masks"]} 次同工具独立推理，逐像素比对原始二值结果。'
          f'工作台发现 {z["deployment"]["services"]} 个服务中的 {z["deployment"]["tools"]} 个工具。'
          "其中异构影像 IRG-McS 缺少 MATLAB 与原生图割依赖，点云显著性 M3C2 缺少原生运行时，Landslide4Sense 缺少原权重，ChangeMamba-BRIGHT 权重与计算图不匹配。"
          "这些工具的受限状态原样保留。点云最近邻距离不代替显著性结果。",
          "## 11　可以支持的结论与下一步",
          diagnose_verdict(h),
          "这项工作验证具体需求、输入契约和已有模型的组合价值。用户目标明确且类型混合时，可以把目标识别和工具分流作为贡献。任务类别已经确定时，应直接和给定类型的固定表比较。"
          "能生成文件不代表目标正确。优先改进项是把用户所需产物与真实输出字段再核对一次，尤其是语义转换、单期与双期、全图与点选。下一轮应使用没有参与设计的新地区和自然提问。",
          "主实验只有五类目标，地理与模型训练样本的完全独立性尚未确认。建筑单项试验、组件级诊断和已中止批次不进入主分数。"
          "此次没有运行 M3，几何一致性依赖既有网格，不作独立配准质量保证。全程使用本地离线模型和公开观测。",
          "## 附录　全部比较策略",
          table(list(tables["summary.csv"][0]),unroll(tables["summary.csv"])),
          "## 工作台可追溯记录",
          table(["验证项目","工作台任务号","运行批次"],
                [[name,z["web"][k]["task"],z["web"][k]["batch"]] for k,name in
            (("control","固定对照"),("mixed","具体需求"),("generic","通用问题"),("sensors","多传感器 Agent"),
             ("sensorcheck","多传感器规则"),("all","18 类 Agent"),("check","18 类关键词"))]),
          "主批次对应 RSPi 集成分支基点 "+z["deployment"]["base"][:12]+"，本机推理环境基点 "+z["deployment"]["mac"][:12]+"，RSPi 宿主 "+z["deployment"]["host"][:12]+"。"
          "派发与原始网络的实现分开保存。工作台回读校验了报告、归档资产、输入序列和逐条返回记录。",
          "首次联合回读时，校验程序把多传感器和通用问题的归档目录误设为功能验收目录。校正了读取路径并保留了原文件与哈希，未改变运行记录、网络或评分方法。"]
    return text
def publish():
    z=get_bundle(); h=z["main"]
    root=FOLDER;root.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256(json.dumps(dict(web=z["web"],source=sha(Path(__file__)),chart=sha(D/"paper_chart.py")),sort_keys=True).encode()).hexdigest()[:16]
    check(not (root/"published.json").exists(),"already published")
    tables={"summary.csv":baseline_rows(h),"coverage.csv":describe_tasks(z),"quality.csv":describe_sources(z),"tasks.csv":sensor_rows(z)}
    base=D/"metrics/monitoring"/h["agent"]["batch"]
    tables["selection.csv"]=select_details(base)
    check(len(tables["selection.csv"])==593 and len(tables["coverage.csv"])==18 and len(tables["tasks.csv"])==4,"report coverage")
    for f,records in tables.items():csvout(root/f,records)
    shutil.copyfile(base/"timings.csv",root/"timings.csv")
    render_figure(root/"comparison.png",h,z["recount"])
    save(root/"audit.json",z)
    save(root/"evidence.json",dict(web=z["web"],deployment=z["deployment"],source=z["provenance"],support=z["support"],
             checks={name:sha(D/name) for name in ["monitor_score.py","monitor_audit.py","verify_mixed.py","compare_requests.py","recount.py","diagnostics.py","briefing.py","paper_chart.py","selection_effect.py","protocol/CHOICE.md","protocol/READBACK.md","archive/analysis-stage/verify_mixed.py"]}))
    memo,points=describe_head(z)
    agent=z["pool"]["combined"]["correct_delivery"]["agent"];rule=z["pool"]["combined"]["correct_delivery"]["rules"]
    points+=[f'九类任务合计 1,087 条请求，Agent 按目标交付 {agent["n"]} 条，关键词按目标交付 {rule["n"]} 条。九类等权后分别为 {pct(agent["by_task"])} 和 {pct(rule["by_task"])}。两批像素精度不合并。',
             '18 类标准问法中两者按要求交付 14 条和 17 条，换问法后为 12 条和 9 条。反例未交付不应产生的结果。']
    detail="\n\n".join(narrative(z,tables)+discussion(z,tables))+"\n"
    methods=["同一序列上的本机模型与关键词分别接收问题和输入字段。模型选择后经过原生预检、检测、文件核验和 RSPi 报告回读。",
       "五类等权。固定组合在每种尺寸上固定一个模型。另与提供正确任务的固定表、全模型投票、通用问题比较。",
       "按母图分层配对重抽。独立脚本直接读取逐图混淆计数复核全部策略和抽样区间。"]
    limits=["593 对图只有 30 种预设说法。未排除训练区域或训练样本重叠。工作台未调用独立配准。",
      "不同任务的变化标签无法互换。九类交付、18 类功能验收、策略重放均与主精度分开报告。",
      "受限工具包括异构影像 IRG-McS、点云显著性 M3C2、Landslide4Sense、ChangeMamba-BRIGHT。"]
    save_publication(root,key,memo+" "+diagnose_verdict(h),points,methods,limits,
        [*tables,"timings.csv","comparison.png","audit.json","evidence.json"],detail,
        f'已核验 7 份工作台报告、1,186 张不同的 RGB 输入、2,184 次固定推理和 {h["verified_repeated_masks"]} 次同工具输出比对。汇总批次 {key}。',"遥感 Agent · 混合变化监测与固定流程对照")
    print(memo)
    return key
if __name__=="__main__":publish()
