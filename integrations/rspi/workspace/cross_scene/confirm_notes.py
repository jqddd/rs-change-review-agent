"""Build the Chinese interpretation from the two closed, predeclared panels."""
from confirm_reader import *
from contribution import BIFA,CF
def table(names,rows):
    def line(cells):return "| "+" | ".join(str(x).replace("|","／").replace("\n"," ") for x in cells)+" |"
    return "\n".join([line(names),line(["---"]*len(names)),*[line(row)for row in rows]])
def mean_label(r):return f'{r["n"]}/{r["requests"]}'
def coverage(z,metric="correct_delivery"):
    x=z["result"]
    return {k:v["overall"][metric] for k,v in x["delivery"].items()}
def delivery_line(z):
    a=coverage(z);s=a["agent"];n=s["requests"]
    return (f'按目标交付 {s["n"]}/{n}（{pc(s["raw"])}），原调度 {a["original"]["n"]}/{n}，关键词 {a["rules"]["n"]}/{n}。'
            f'相对关键词相差 {gap(s["raw"]-a["rules"]["raw"])}。')
def matched_line(z,arm="original"):
    key="matched" if arm=="original" else "keywords"
    v=z["result"][key];title=ROLES[arm]
    if "undefined" in v:return f'与{title}的共同结果缺少 {", ".join(v["undefined"])}，无法计算五类等权宏 F1。'
    a=v["summary"]["agent"]["macro"];b=v["summary"][arm]["macro"]
    ci=v["bootstrap"]["paired"][arm]
    return (f'在与{title}均有同网格结果的 {v["n"]} 对图上，参考调度宏 F1 为 {pc(a)}，{title}为 {pc(b)}。'
            f'差值 {gap(a-b)}，95% 区间 {interval(ci)} 个百分点。')
def headline(z):
    x=z["result"];main=x["primary"];ci=main["bootstrap"]["best"]
    return summary(x)+majority(ci)+"。"
def extra_line(z):
    m=z["result"]["primary"]["checks"][0]
    return f'若事先知道正确任务，用较强的固定任务表可得 {pc(m["table"])}，参考调度与它相差 {gap(m["agent"]-m["table"])}。最强全模型投票为 {pc(m["voting"])}。'
def delivery_table(z):
    result=z["result"];stats=z["explain"]["profiles"]
    lines=[]
    for key,name in ROLES.items():
        x=result["delivery"][key]["overall"];a=x["correct_delivery"];c=stats[key]
        lines.append([name,mean_label(x["correct_task"]),mean_label(a),pc(a["by_task"]),pc(a["by_phrase"]),
                      x["automatic"]["n"],c["review"],c["off_goal"],c["missing"]])
    return table(["流程","识别任务","按目标交付","任务等权","问法等权","自动完成","交付待复核","有产物但不符","无产物"],lines)
def question_table(z):
    rows=[]
    for arm,name in (("rules","关键词"),("original","原调度")):
        v=z["explain"]["paired"][arm]["correct_delivery"];p=v["phrases"]
        rows.append([name,v["both"],v["neither"],v["gain"],v["loss"],v["different"],
                     f'{p["win"]} / {p["tie"]} / {p["loss"]}'])
    return table(["与参考调度比较","双方达成","双方未达成","仅参考达成","仅对照达成","净变化","按问法胜 / 平 / 负"],rows)
def per_task(z):
    x=z["result"]["delivery"]
    rows=[]
    for task,desc in TASKS.items():
        if task not in x["agent"]["tasks"]:continue
        data=[x[m]["tasks"][task] for m in ROLES]
        row=[task+" "+desc,data[0]["correct_delivery"]["requests"]]
        rows.append(row+[v["correct_delivery"]["n"] for v in data]+[v["automatic"]["n"] for v in data])
    return table(["监测目标","请求","参考交付","原版交付","关键词交付","参考自动","原版自动","关键词自动"],rows)
def summary_table(x):
    rows=[]
    for comp in paths_for("fresh",x)[:6]:
        if "missing" in comp:
            rows.append([comp["name"],comp["samples"],"来源缺失","—","—","—"])
            continue
        ci=interval(comp["interval"]) if comp["interval"] else "无"
        rows.append([comp["name"],comp["samples"],pc(comp["agent"]),pc(comp["fixed"]),diff(comp["gap"]),ci])
    return table(["比较对象","共同图对¹","参考调度","对照","差值（百分点）","差值 95% 区间（百分点）"],rows)
def fixed_choice(x):
    p=x["primary"];score=p["summary"];s=score["agent"]
    ranking=sorted(cm.BASE,key=lambda k:-score[k]["macro"])
    rows=[]
    for k in ["agent",*ranking,*cm.TABLES,*cm.VOTING]:
        a=score[k];m=a["pooled"]
        rows.append([label(k),pc(a["macro"]),pc(a["macro_iou"]),pc(a["micro"]),pc(m["precision"]),pc(m["recall"]),
                    f'{m["fp"]:,}',f'{m["fn"]:,}'])
    return table(["固定模型依次对应 256 / 512","宏 F1","宏 IoU","合并 F1","合并精确率","合并召回","误报像素","漏报像素"],rows)
def cases(z):
    rows=[]
    for field,systems in (("correct_delivery",["rules","original"]),("automatic",["rules","original"])):
        for arm in systems:
            r=z["explain"]["paired"][arm][field]
            rows.append(["交付" if field=="correct_delivery" else "自动",ROLES[arm],r["both"],r["gain"],r["loss"],r["neither"]])
    return rows
def components_text(f):
    r=f["explain"]["components"]
    if "undefined" in r:return "有目标缺少新旧共同输出，不能完整拆分。"
    a=r["f1"];d=r["deltas"]
    return table(["共同样本上的顺序替换","宏 F1","与上一步相差（百分点）"],
       [["原调度实测",pc(a["original"]),"—"],
        ["只在原双候选处按历史固定用 BiFA",pc(a["prior_bifa"]),diff(d["historical_preference"])],
        ["换为新任务判断，双候选仍固定用 BiFA",pc(a["updated_bifa"]),diff(d["updated_routing"])],
        ["参考调度实测",pc(a["agent"]),diff(d["actual_choice"])]])
def selected_line(z):
    t=z["result"]["delivery"]["agent"];s=z["explain"]["profiles"]["agent"]
    return (f'预检后只有一个候选 {t["single"]} 条，有多个候选 {t["multi"]} 条，没有候选 {t["none"]} 条。'
       f'额外提供历史成绩 {s["history"]} 次。BiFA-SYSU 与 ChangeFormer-DSIFN 同时可用的 {s["double"]} 条中，'
       f'实际选择前者 {s["chosen"].get(BIFA,0)} 次，后者 {s["chosen"].get(CF,0)} 次。')
def route_table(z):
    rows=[]
    for k,n in ROLES.items():
        e=z["explain"]["profiles"][k];t=z["result"]["delivery"][k]
        rows.append([n,t["none"],t["single"],t["multi"],e["planning"],e["model"],f'{e["median_plan"]:.2f}',f'{e["median_rpc"]:.2f}',f'{e["median_sum"]:.2f}'])
    return table(["流程","无候选","单候选","多候选","规划调用","检测调用","规划中位秒","工具中位秒","二者之和中位秒"],rows)
def sensor_table(z):
    detail=z["explain"]["sensors"]
    rows=[]
    for d in ("urban","flood","burn","slide"):
        item=detail["agent"][d]
        def value(k):
            m=detail[k][d]
            return f'{m["scored"]}/{m["n"]} · {pc(m["f1"])}'
        rows.append([SOURCES[d],*[value(k) for k in ROLES],f'{item["pixels"]:,}'])
    return table(["来源","参考调度","原调度","关键词","参考调度有效像素"],rows)
def decision_text(f):
    p=f["result"]["primary"];m=p["checks"][0];ci=p["bootstrap"]["best"]
    delivery=coverage(f);a=delivery["agent"];rules=delivery["rules"]
    if ci["included"] and ci["low"]>0:
        primary="这批数据支持在任务混合、每种尺寸固定一个模型的条件下，用需求驱动的分流提升目标变化范围精度。"
    else:
        primary="这批数据没有证明五类等权精度稳定超过最强尺寸固定组合。"
    if a["n"]>rules["n"]:
        diffnum=a["n"]-rules["n"]
        benefit=f'可直接展示的交付差异是，在 {a["requests"]} 条混合请求上，比规则型 Agent 多按要求交付 {diffnum} 条。'
    elif a["n"]==rules["n"]:
        benefit="参考调度和关键词在本批按目标交付数上打平。"
    else:benefit=f'规则型 Agent 比参考调度多交付 {rules["n"]-a["n"]} 条。'
    if m["agent"]<=m["table"]+1e-10:
        limit="当业务系统已经给出可靠任务代码时，固定任务表仍然值得保留。"
    else:limit="与知道任务的固定表仍需在新地区和真实问法上复核。"
    return primary+benefit+limit
def data_table(z):
    x=z["result"];p=x["primary"];agg=p["summary"];best=p["checks"][0]["best"];data=readjson(C/"sources.json")
    rows=[]
    for d in cm.SPLITS:
        a,b=agg["agent"]["by_source"][d],agg[best]["by_source"][d]
        rows.append([source(d,"fresh"),cm.SPLITS[d],data["sources"][d],a["n"],p["bootstrap"]["units"][d],
           pc(a["f1"]),pc(b["f1"]),diff(a["f1"]-b["f1"]),pc(a["precision"]),pc(a["recall"])])
    return table(["来源","目标","输入","共同图对","抽样单位","参考 F1","固定 F1","差值（百分点）","参考精确率","参考召回"],rows)
def semantic_text(f):
    rows=[]
    for arm,values in f["evidence"]["semantic"].items():
        for key,m in values.items():
            rows.append([ROLES[arm],key,f'{m["valid_pixels"]:,}',pc(m["macro_f1"]),pc(m["miou"])])
    if not rows:return "未收到可以另算前后地类的完整输出。"
    return "SECOND 的前后地类另外检查。仅计确实交出相应地类图的请求，类别按原项目定义，分母可能不同。\n\n"+table(["调度","产物","有效像素","类别宏 F1","类别 mIoU"],rows)
def memo(f,d,old):
    x=f["result"];m=x["primary"]["checks"][0];p=x["primary"]
    g=f["explain"]["history"];pair=f["explain"]["components"];v=old["main"]
    sec=coverage(f,"automatic");kw=f["explain"]["paired"]["rules"]["correct_delivery"]
    text=["# 混合变化监测中，Agent 的优势在哪里？",
        "**"+headline(f)+"**",decision_text(f),
        "## 组会上先讲哪三点",
        "1. **原方法的局限。** 首轮 593 对图有 573 对共同结果，原调度五类宏 F1 为 54.59%，最强尺寸固定流程为 58.49%。原流程会把某些耕地变化和地类转换的要求混淆。遇到 48 次双候选时全部选了 ChangeFormer，缺少已验证的本地依据。",
        "2. **改进调度。** 用本机 Qwen 明确区分用户要的变化范围、前后地类和特定的概率产品。双候选时补充首轮最早 12 对同类图的汇总 F1。BiFA-SYSU 为 78.03%，ChangeFormer 为 36.13%。检测器、权重和阈值保持原样。",
        "3. **重新检验。** 7 个来源、966 对新图、50 种新问法打乱后进入相同工作台，按相同顺序运行原调度、参考调度和规则型 Agent。预检和执行独立完成。另做 3,544 次固定模型推理。"+matched_line(f),
        "## 公平比较的分母",
        summary_table(x),
        "¹ 各行只比较双方都有有效二值图的样本。最后一行使用所有图，将未交付的每个像素计错。各行的分母可能不同。尺寸固定对照只看输入尺寸，取 12 个组合的最高值。配对重抽 5,000 次，每次重选最强组合。事先知道正确任务的表额外获得任务类别。",
        "## 按目标交付",
        delivery_line(f)+f'参考调度自动完成 {sec["agent"]["n"]}/966，关键词自动完成 {sec["rules"]["n"]}/966。需要复核的有效结果也计入交付。',
        question_table(f),selected_line(f),
        "## 九类合并后还能否工作",
        "把首轮五类图像与雷达洪水、火烧迹地、滑坡和多光谱城市变化合在一起，参考调度在同一队列逐条真实执行，切换任务 882 次。"+delivery_line(d),
        "原调度和关键词沿用两个分开的首轮批次。九类回测包含历史参考样本，仅用于验证链路与解释收益。各传感器的像素成绩单列。18 类功能验收另报，建筑单项不计分。",
        "## 可讨论的边界",
        "初判依据是中文需求和输入字段。预检后仅有多个候选时还有工具选择空间。提供泛泛的“找出变化”无法表达只看道路还是耕地。任务分流、工具预检和历史证据共同作用。不能把全部差值归给大模型。",
        "这一轮在看到首轮后设计。新图不存在与首轮完全重复的 RGB 帧，尚不能排除相邻区域与模型训练重叠。没有独立验证几何配准。本轮四组对照已拆开验证说明和历史成绩的作用。下一步可由独立标注者撰写真实需求，按地区和时间隔离数据，验证历史表换地区后能否保持优势。",
        "相关证据见 [独立复验](独立复验.html)、[首轮原始结果](变化监测实测.html) 和复算包中的逐图计数。"]
    return "\n\n".join(text)+"\n"
