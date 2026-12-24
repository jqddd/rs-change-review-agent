"""Chinese results for the language backend, single detector and offline scheduling comparisons."""
from confirm_reader import D,C,TASKS,SOURCES,pc,diff,gap,label,interval,readjson,require
from confirm_notes import table
from contribution import BIFA,CF,filehash
from extra_recount import cleaned
from pathlib import Path
import confirm_math as cm
import json,sys
B=D/"deepseek"
NAMES={"dsfresh":"DeepSeek 改进","dsbase":"DeepSeek 原调度","qwen":"Qwen 改进","qwenbase":"Qwen 原调度",
       "rules":"规则型 Agent","dsmix":"DeepSeek 改进"}
MIX={"agent":"本机五类","dsfresh":"DeepSeek 五类","mix":"本机九类","dsmix":"DeepSeek 九类"}
TITLES={"dsprobe":"九类试跑","dsfresh":"新图加说明和历史","dsmix":"九类合并回测","dsbase":"新图原调度","tinyfixed":"固定 TinyCD"}
METHODS={"agent":"大模型","rules":"原关键词","manifest":"清单且有命中时用规则","single":"恰好命中一类时用规则"}
def money(units):
    return f'{units/100_000_000:.8f}'
def load_all():
    both=readjson(B/"comparisons.json")
    docs={t:readjson(B/t/"results.json")for t in ("dsfresh","dsmix","dsbase")}
    schedule={k:readjson(D/"scheduling"/(k+".json")) for k in MIX}
    costs=readjson(B/"usage.json")
    single=readjson(D/"specialist/results.json")
    jobs={k:cleaned(readjson(B/k/"evidence.json")) for k in docs}
    jobs["dsprobe"]=cleaned(readjson(B/"pilot-ok.json"))
    jobs["tinyfixed"]=cleaned(readjson(D/"specialist/evidence.json"))
    for name,doc in docs.items():
        k=both["groups"][name]
        require(k["coverage"]["n"]==doc["contacts"] and doc["primary"]["n"]==k["vs_fixed"]["n"],"provider support")
        require(costs["panels"][name]["usage"]==jobs[name]["api"]["usage"],"usage drift")
        require(jobs[name]["counts"]==filehash(B/name/"counts.csv") and jobs[name]["requests"]==filehash(B/name/"requests.csv"),"inputs")
    return dict(comparisons=both,results=docs,policies=schedule,usage=costs,single=single,evidence=jobs)
def decision(name,obj):
    v=obj["results"][name];p=v["primary"];r=p["checks"][0]
    count=v["delivery"]["agent"]["overall"]
    return (f'{NAMES[name]}在 {p["n"]}/{v["n"]} 对可比光学图上，五类宏 F1 为 {pc(r["agent"])}，最强尺寸固定组合为 {pc(r["fixed"])}，'
           f'相差 {gap(r["gap"])}，差值的 95% 区间为 {interval(p["bootstrap"]["best"])} 个百分点。'
           f'按目标交付 {count["correct_delivery"]["n"]}/{v["contacts"]} 条，自动完成 {count["automatic"]["n"]} 条。')
def keyword(obj):
    z=obj["policies"]["dsfresh"]["measurements"]["rules"];p=z["primary"];s=z["stats"]
    return (f'关键词规则型 Agent 在有掩膜的 {z["n"]} 对上获得 {pc(p["agent"])}，相同输入上的最强尺寸固定组合为 {pc(p["fixed"])}，'
        f'相差 {gap(p["gap"])}。它在 966 条中按目标交付 {s["correct_delivery"]} 条，另有 {s["off_target"]} 条交付不符，{s["missed"]} 条未交付。')
def boundary(obj):
    g=obj["comparisons"]["groups"]["dsfresh"]
    p=obj["results"]["dsfresh"]["primary"];m=p["checks"][0]
    table_diff=m["agent"]-m["table"]
    start=(f'如果业务系统预先提供了正确任务，较强查表流程为 {pc(m["table"])}。DeepSeek 与其相差 {gap(table_diff)}，'
           f'{g["vs_table"]["equal"]}/{p["n"]} 对的逐图混淆计数完全相同。')
    return start+("这组数据支持按任务分流，无法证明语言模型具有独占的像素精度优势。" if table_diff<=1e-10 else
        "查表取得了额外的正确类别信息。更换地区和问题表达后的差值仍需验证。")
def mixed(obj):
    a=obj["comparisons"]["nine"]["arms"]
    return "九类按同一顺序实测 1,087 条，按目标交付分别为"+"、".join(f'{NAMES[k]} {a[k]["correct_delivery"]}'for k in ("dsmix","qwen","qwenbase","rules"))+"。这批包含开发样本，验证的是交付和任务切换。"
def cost(obj):
    z=obj["usage"]["totals"]
    return (f'四批共 {z["n"]:,} 条请求，取得 {z["api"]:,} 条有效回复。按高峰价估计有效回复至多 {money(z["upper"])} 元，'
       f'另有 {z["held"]} 次未确认请求预留 {money(z["reserve"])} 元。合计上界 {money(z["maximum"])} 元，授权上限 10 元。实际扣款以平台账单为准。')
def match_note(obj,kind,alias,title):
    m=obj["results"]["dsfresh"][kind]
    if "undefined" in m:return f'与{title}共同输出缺少来源，未计算五类宏 F1。'
    s=m["summary"];pairs=obj["comparisons"]["groups"]["dsfresh"]["decisions"][alias]
    return (f'与{title}共同有图 {m["n"]} 对。DeepSeek 宏 F1 为 {pc(s["agent"]["macro"])}，对方为 {pc(s[alias]["macro"])}，'
       f'差值 {gap(m["versus"][alias])}，95% 区间 {interval(m["bootstrap"]["paired"][alias])} 个百分点。'
       f'在全部 966 条上只由 DeepSeek 按要求交付 {pairs["gain"]} 条，只由对方按要求交付 {pairs["loss"]} 条。')
def coverage_grid(panel):
    rows=panel["arms"]
    return table(["调度","识别正确","按目标交付","自动完成","有效待复核","交付不符","无产物","任务等权交付","问法等权交付","规划调用"],
        [[NAMES[k],q["correct_task"],f'{q["correct_delivery"]}/{q["n"]}',q["automatic"],q["review"],q["off"],q["missing"],
           pc(q["by_task"]),pc(q["by_question"]),f'{q["plans"]:,}']for k,q in rows.items()])
def goal_grid(panel):
    z=panel["arms"];first=next(iter(z.values()))["goals"]
    return table(["监测目标","请求",*[NAMES[t]for t in z]],[[title,first[g]["n"],*[q["goals"][g]["correct_delivery"] for q in z.values()]]
          for g,title in TASKS.items()if g in first])
def domain_grid(p):
    v=p["summary"];best=p["checks"][0]["best"];manual=p["checks"][0]["manual"]
    return table(["目标","Agent","尺寸固定","差值（百分点）","已知目标查表"],
        [[g,pc(x),pc(v[best]["by_goal"][g]),diff(x-v[best]["by_goal"][g]),pc(v[manual]["by_goal"][g])]
         for g in cm.PRIORITY for x in [v["agent"]["by_goal"][g]]])
def predictions(obj):
    a=obj["results"];q=readjson(C/"fresh/results.json")
    groups=[("dsfresh",a["dsfresh"]["primary"],a["dsfresh"]["lower"]),("dsbase",a["dsbase"]["primary"],a["dsbase"]["lower"]),
        ("qwen",q["primary"],q["lower"]),("qwenbase",q["original"],None)]
    grid=[]
    for tag,z,low in groups:
        m=z["checks"][0]
        if low is None:
            low=cm.view(cm.parse(C/"fresh"),("original",*cm.FIXED),bound=True)
        grid.append([NAMES[tag],z["n"],pc(m["agent"]),pc(m["fixed"]),diff(m["gap"]),pc(m["table"]),pc(m["voting"]),pc(low["checks"][0]["agent"])])
    r=obj["policies"]["dsfresh"]["measurements"]["rules"];m=r["primary"]
    grid.append([NAMES["rules"],r["n"],pc(m["agent"]),pc(m["fixed"]),diff(m["gap"]),pc(m["table"]),pc(m["voting"]),pc(r["lower"]["agent"])])
    return table(["组别","共同图对","宏 F1","尺寸固定最高","相差（百分点）","已知目标查表","较强投票","全漏交判错下界"],grid)
def single_line(obj):
    t=obj["comparisons"]["tiny"];f=t["selected"];s=t["selected_cases"];p=t["main"]
    return (f'把同一建筑权重 TinyCD 固定用于五类混合需求，在 {p["n"]} 对共同输出上宏 F1 为 {pc(p["tiny"]["macro"])}，'
            f'DeepSeek 改进调度为 {pc(p["a"]["macro"])}。当任务确为森林且按目标交付 ForestChat 时，'
            f'{f["n"]} 对上的 F1 分别为 {pc(f["tiny"]["macro"])} 和 {pc(f["a"]["macro"])}。'
            f'其中 {s["positive"]} 对确有变化，按单图 F1 比较，ForestChat {s["wins"]} 胜、{s["ties"]} 平、{s["losses"]} 负。')
def tiny_grid(obj):
    rows=[]
    for name,z in [(n,obj["single"][k]) for n,k in [("首轮 Qwen 原版","first_original"),("新图 Qwen 原版","fresh_original"),("新图 Qwen 改进","fresh_agent")]]+[("新图 DeepSeek 改进",obj["comparisons"]["tiny"])]:
        p=z["main"];x=z["selected_cases"];q=z["native"];b=z["lower"]
        rows.append([name,f'{p["n"]}/{z["total"]}',pc(p["a"]["macro"]),pc(p["tiny"]["macro"]),interval(p["ci"]),
           f'{q["n"]} 对 · {pc(q["a"]["macro"])} / {pc(q["tiny"]["macro"])}',pc(b["a"]["macro"]),f'{x["wins"]} / {x["ties"]} / {x["losses"]}'])
    return table(["同一批输入","共同图对","Agent","TinyCD","差值区间（百分点）","仅 256 像素，Agent / TinyCD","Agent 下界","森林正例胜 / 平 / 负"],rows)
def mixed_grid(obj):
    g=obj["comparisons"]["nine"]
    return table(["同序运行","光学交付 / 593","扩展交付 / 494","光学自动","扩展自动","调度调用","检测次数"],
       [[NAMES[k],x["rgb"]["correct_delivery"],x["other"]["correct_delivery"],x["rgb"]["automatic"],x["other"]["automatic"],
          x["plans"],x["models"]]for k,x in g["arms"].items()])
def sensor_grid(obj):
    z=obj["comparisons"]["groups"]["dsmix"]["sensors"]
    def value(g):
        return f'{g["scored"]}/{g["n"]} · {pc(g["f1"])}'
    return table(["扩展观测","DeepSeek","本机 Qwen","分批规则","DeepSeek 有效像素"],
         [[SOURCES[d],*[value(z[t][d]) for t in ("agent","original","rules")],f'{item["pixels"]:,}']for d,item in z["agent"].items()])
def strategy_grid(obj):
    rows=[]
    for tag in ("dsfresh","dsmix","agent","mix"):
        z=obj["policies"][tag];group=z["measurements"]
        for arm,caption in METHODS.items():
            if arm=="manifest" and z["requests"]==966:continue
            q=group[arm];s=q["stats"]
            rows.append([MIX[tag],caption,s["correct_delivery"],s["automatic"],s["off_target"],s["missed"],s["api"],
                         q["n"],pc(q["primary"]["agent"]),f'{q["shared_n"]} · {pc(q["shared"]["agent"])}'])
    return table(["输入","策略","交付","自动","不符","无产物","语言调用","有图","光学宏 F1","共同图对 · 宏 F1"],rows)
def evidence_grid(obj):
    data=[]
    for tag,title in TITLES.items():
        ev=obj["evidence"][tag]["web"]
        if tag in ("dsfresh","dsmix","dsbase"):ev=ev[tag]
        data.append([title,ev["task"],ev["batch"]])
    return table(["工作台记录","任务号","批次"],data)
def usage_grid(obj):
    rows=[]
    for name in ("dsprobe","dsfresh","dsmix","dsbase"):
        q=obj["usage"]["panels"][name];u=q["usage"]
        rows.append([TITLES[name],q["n"],u["api"],q["choices"],u["restored"],q["held"],u["hits"],u["misses"],u["output"],money(q["maximum"])])
    return table(["批次","请求","回复","其中选模","恢复已有","无回执","输入命中","输入未命中","输出","上界（元）"],rows)
def brief(obj):
    return [decision("dsfresh",obj),boundary(obj),keyword(obj),mixed(obj),single_line(obj),cost(obj)]
def report(obj):
    ds=obj["results"]["dsfresh"];p=ds["primary"];m=p["checks"][0];lower=ds["lower"]["checks"][0]
    all_data=obj["comparisons"];five=all_data["five"];nine=all_data["nine"];sample=all_data["prefix"]
    delta=five["ds_change"];paired=five["shared"];a=five["arms"]["dsfresh"];cases=all_data["groups"]["dsfresh"]
    s=cases["profile"];duel=cases["vs_fixed"];counts=all_data["tiny"]["selected_cases"];zero=counts["negative"]
    common=sample["common_rule"];e=common["micro"];u=sample["summary"]
    dual=obj["policies"]["dsfresh"]["measurements"]["agent"]["stats"]
    q=obj["policies"]["dsmix"]["measurements"];mix=q["agent"]["stats"];costly=q["manifest"]["stats"]
    g=nine["split_vs_joined"]
    shared="共同掩膜未覆盖全部来源，无法汇总。" if "undefined" in paired else (
        f'五组共同有图 {paired["n"]} 对。此时宏 F1 为'+"、".join(NAMES[k]+" "+pc(v)for k,v in paired["f1"].items())+"。这个交集更偏向各组都容易处理的输入。")
    impact="同一模型的共同样本不足。" if "undefined" in delta else (
        f'DeepSeek 原调度与改进调度同时交图 {delta["n"]} 对。在相同输入上，改进调度 {pc(delta["f1"]["dsfresh"])}，原调度 {pc(delta["f1"]["dsbase"])}，'
        f'相差 {gap(delta["gap"]["dsbase"])}，95% 区间 {interval(delta["bootstrap"]["paired"]["dsbase"])} 个百分点。')
    win=duel["n"]-duel["empty"]
    info=("九类同序的规则结果与早先分批的交付标记逐条一致。" if g["gain"]+g["loss"]==0 else
       f'九类同序的规则调度与分批记录相比，按目标交付发生 {g["gain"]+g["loss"]} 条改变，下文单独列出分批结果。')
    agreement=dual["consistent_language"]==dual["duo_language"]>0
    lines=["# 混合变化监测中，哪些决定值得交给大模型",
      "**"+decision("dsfresh",obj)+"**",boundary(obj),keyword(obj),
      "本试验让用户用中文说明目标。规则型 Agent 和大模型 Agent 共用同一个 RSPi 项目、输入检查、工具候选、真实 MCP 推理及产物核验流程。所有组均已移除 M3，输入按当前网格处理。语言模型接收需求和输入字段名，多候选时可见工具及匿名影像统计。它不能读取测试标签、文件名和来源。这里检验的是把用户要求送到合适工具的能力。",
      "## 先看 100 条，再看整批",
      f'按用户要求，在整批运行期间取匿名冻结顺序的前 100 条。DeepSeek 宏 F1 为 {pc(u["agent"])}，尺寸固定为 {pc(u["fixed"])}，相差 {gap(u["gap"])}。'
      f'前 100 条的交付、选择和 {sample["entries"]:,} 组逐图像素计数已与整批档案核对。后面的 966 条包含这 100 条，不能加成 1,066 条。',
      f'规则也有图的 {common["n"]} 对缺少一个综合地物来源，只能换用合并像素 F1。此时规则为 {pc(e["rules"])}，DeepSeek 为 {pc(e["agent"])}，同口径最高固定组合为 {pc(e[common["best"]])}。这三项可以横向比较，不和前面的宏 F1 相减。',
      "## 五类新图的同输入比较",
      "原调度与改进调度共用检测器。改进只增加产物说明，并在两款 256 像素综合地物模型都可用且需求均衡时给出首轮 12 对图的参考成绩。七个来源和 50 种测试问法与首轮隔离。追加 DeepSeek 时，已看过本机 Qwen 结果。这是相同数据上的追加对照。不能把它另算为一次全新外测。",
      coverage_grid(five),goal_grid(five),
      "有效交付要求目标、操作、产物和文件核验均符合需求。自动完成只计无需复核的有效交付。任务及问法等权列分别先算每类和每种问法的正确交付率，再取均值。重复的文字不会构成同等数量的独立新问题。推理开销包括规划和检测，语言调用更少不一定意味着总时间更短。",
      predictions(obj),
      f'各行只在该组和固定流程都交出同网格二值图的样本上算精度，目标判断错但有图的仍计入。最后一列用全部 966 条，将缺图的每个像素判错。此时 DeepSeek 改进为 {pc(lower["agent"])}，最强尺寸固定为 {pc(lower["fixed"])}。该下界只用于检查缺失的影响。',
      shared,impact,match_note(obj,"matched","original","本机 Qwen 改进版"),match_note(obj,"keywords","rules","规则型 Agent"),
      "## 改进来自哪些目标",
      f'主对照忽略用户目标，每种输入尺寸固定一个检测器。每对 256 像素图分别执行 4 个候选，每对 512 像素图执行 3 个，独立推理共 3,544 次。12 个组合中整批最高的一套为 {label(m["best"])}。各子类均沿用这一套。变化像素按来源合并后评价，森林和综合地物的两个来源在目标内各占一半，五类各占 20%。语义只评价变化区域。按来源分层，以母图为单位配对重抽 5,000 次，每次重新确定最强尺寸组合。',
      domain_grid(p),
      f'在 {win} 对确有变化且双方有图的输入上，单图 F1 是 DeepSeek {duel["win"]} 胜、{duel["tie"]} 平、{duel["loss"]} 负。另有 {duel["empty"]} 对空标签，DeepSeek 在其中 {duel["agent_fp"]} 对误报，共 {duel["agent_pixels"]:,} 像素。固定组合在 {duel["peer_fp"]} 对误报，共 {duel["peer_pixels"]:,} 像素。所有空标签都在按来源汇总时计入误报。',
      f'新图中有 {s["options"].get("1",0)} 条只剩一个合法工具，{s["options"].get("0",0)} 条无可用工具。两款综合地物工具同时可用 {s["double"]} 次，其中 {s["chosen"].get(BIFA,0)} 次选了 BiFA-SYSU，{s["chosen"].get(CF,0)} 次选了 ChangeFormer-DSIFN。',
      "## 固定为建筑模型，森林任务是否一定会输",
      single_line(obj),tiny_grid(obj),
      f'森林中两组都有结果且 ForestChat 按目标交付的空标签共 {zero["empty"]} 对。ForestChat 误报 {zero["agent_pixels"]:,} 像素，TinyCD 误报 {zero["tiny_pixels"]:,} 像素。'
       +("存在单张反例，所以选对场景也不能保证每张都优于建筑模型。" if counts["losses"]>0 else "即使这批样本没有单张落败，也不能推断其他地区每张都能赢。"),
      "固定 TinyCD 在两轮 1,559 对图上使用同一 LEVIR-CD 权重。1,051 对在原生 256 像素上直接推理，另 508 对各切成四个 256 像素窗口并在原坐标拼回。合计 3,083 个窗口。没有增加建筑任务。这一项只分析模型错配，切块还有额外开销。差值区间的单位是百分点，森林胜负只计算选中 ForestChat 且有真实变化的同网格图。",
      "## 扩展到九类任务",
      mixed(obj),coverage_grid(nine),goal_grid(nine),mixed_grid(obj),
      f'同一序列切换任务 {nine["switches"]} 次，混合 41 种问法和多种观测。12 对历史样本也在这一批中，故只作开发回测。'+info,
      decision("dsmix",obj),sensor_grid(obj),
      "表内按来源显示可评分数量 / 请求数与变化类 F1。原分批规则用于这里的传感器像素检查。同序交付统计使用重新执行的规则流程。不同传感器的有效区、网格和任务不同，不能合并成一个像素分数。滑坡为同一事件少量窗口，火烧数据部分区域可能与权重训练重合。",
      "## 哪些调度可以交给规则",
      "下表的大模型和关键词来自工作台实测。另两项组合只在已保存的同一输入上选用一条完整记录。条件只读取需求文本与输入类型，不看模型结果和真实标签。分批规则用于九类离线重放。表内语言调用是按所选记录相加的次数。并未实际重跑组合，也未据此扣减实付金额。",
      strategy_grid(obj),
      f'九类 DeepSeek 对照中，仅当输入是分析清单且关键词有命中时改走规则，语言调用从 {mix["api"]:,} 次变为 {costly["api"]:,} 次，按目标交付从 {mix["correct_delivery"]} 条变为 {costly["correct_delivery"]} 条。'
        +f'对五类新图，按历史最高成绩排序与实际二次选模相同 {dual["consistent_language"]}/{dual["duo_language"]} 次。'
        +(f'本批次有机会少调 {dual["duo_language"]} 次模型，仍需另做在线测试。' if agreement else "尚不能将二次选择全部等同于查表。"),
      "适合验证的部署方案是先识别需求，再按输入兼容性选候选。对稳定的双候选保留可追溯的同任务历史成绩。多义问题或缺少同类证据时保留语言模型或转复核。历史表只含 12 对已标注图，并未自动学习新权重。本实验没有改变工作台日常调度。",
      "## 工作台与费用凭证",
      evidence_grid(obj),usage_grid(obj),cost(obj),
      "DeepSeek Flash 关闭思考，使用结构化输出。只发送登记的公开文本、工具说明和匿名数值。原图、标签和文件路径留在本机。九类试跑先通过再执行整批。试跑报告首次数值键顺序的校验失败，按原 MCP 调用顺序复核字节后直接登记，未重复付费获取。临时会话已关闭。",
      "价格按[官方模型与价格](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)的峰值计算，每百万 token 的命中输入、未命中输入、输出单价分别为 0.04、2 和 8 元。未收到完整用量的尝试保留全额预留。程序额外保留 0.20 元安全空间。",
      "独立性限制包括措辞重复、母图和地理区域相关、预训练与检测权重的训练成员名单不完整。输入缺少独立的几何校正结论。不能将本结果外推到未知错位、陌生地区或全部 18 类任务。"]
    return "\n\n".join(lines)+"\n"
def memo(text,obj):
    loc=text.index("## 组会上先讲哪三点")
    block=["## 追加的语言模型与规则对照",*brief(obj)[:3],mixed(obj),
       "各行都是同一批数据上的比较。详见 [DeepSeek 与规则调度](DeepSeek与规则调度.md) 和 [十二种固定组合](固定流程对照.html)。"]
    return text[:loc]+"\n\n".join(block)+"\n\n"+text[loc:]
def write(obj):
    require(not (B/"relay.json").exists(),"relay still live")
    dst=D/"DeepSeek与规则调度.md"
    dst.write_text(report(obj),encoding="utf8")
    print(dst.name,filehash(dst),*brief(obj),sep="\n")
if __name__=="__main__":write(load_all())
