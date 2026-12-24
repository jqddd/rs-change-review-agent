"""Create one native RSPi report for the registered first study and its independent follow-up."""
from confirm_notes import *
from confirm_chart import figure
from confirm_publish import proof,TITLES
import paired_notes,paired_publish,verify_paired
import ds_notes,ds_readback,fixed_publish,extra_recount,ds_usage
from monitor_publish import save_publication
from report import csvout
from verify_mixed import check_workbench
from verify_followup import check_both
from setup_tools import save
from final_integrity import check_frozen
import contribution,shutil
from pathlib import Path
FIRST=D/"metrics/initial"
OUT=D/"metrics/report"
ORIG=("check","all","control","mixed","sensors","sensorcheck","generic")
def read_old():
    frozen=readjson(FIRST/"publication.json")
    for file,digest in frozen["digests"].items():require(filehash(FIRST/file)==digest,file)
    old=readjson(FIRST/"audit.json")
    require(check_workbench(ORIG)==old["web"],"changed workbench results")
    return old
def export_tables(root,docs,matched,more):
    data=[];by_goal=[];by_source=[];selected=[];times=[]
    panels={key:(key,item,C/key,ROLES) for key,item in docs.items()}
    for tag,item in more["results"].items():
        phase="development" if tag=="dsmix" else "fresh"
        details=dict(result=item,explain=dict(profiles=dict(agent=more["comparisons"]["groups"][tag]["profile"])))
        panels[tag]=(phase,details,D/"deepseek"/tag,{"agent":ds_notes.NAMES[tag]})
    for tag,(phase,doc,where,roles) in panels.items():
        caption=PHASES[phase]+" · "+(ds_notes.NAMES[tag] if tag in more["results"] else "本机 Qwen")
        x=doc["result"];p=x["primary"]
        for k in ("agent",*cm.FIXED):
            q=p["summary"][k];m=q["pooled"]
            data.append(dict(样本=caption,共同图对=p["n"],方案=k,模型或策略=roles["agent"] if k=="agent" else label(k),宏F1=q["macro"],宏IoU=q["macro_iou"],
                合并F1=q["micro"],精确率=m["precision"],召回率=m["recall"],误报=m["fp"],漏报=m["fn"],
                最优尺寸固定=k==p["checks"][0]["best"]))
            for d,row in q["by_source"].items():
                by_source.append(dict(样本=caption,目标=cm.SPLITS[d],来源=source(d,phase),方案=k,图对=row["n"],
                       抽样单位=p["bootstrap"]["units"][d],**{s:t for s,t in row.items()if s!="n"}))
        for role,name in roles.items():
            v=x["delivery"][role]
            for t,detail in [("全部",v["overall"]),*v["tasks"].items()]:
                a=detail["correct_delivery"]
                by_goal.append(dict(样本=caption,流程=name,任务=TASKS.get(t,t),请求=a["requests"],
                    任务命中=detail["correct_task"]["n"],严格交付=a["n"],自动完成=detail["automatic"]["n"],
                    有二值图=detail["binary_available"]["n"],交付率=a["raw"],任务等权=a["by_task"],问法等权=a["by_phrase"]))
            flags=doc["explain"]["profiles"][role]
            times.append(dict(样本=caption,流程=name,请求=flags["n"],规划调用=flags["planning"],检测次数=flags["model"],
                   规划总秒=flags["plan"],调用总秒=flags["rpc"],规划中位秒=flags["median_plan"],
                   调用中位秒=flags["median_rpc"],二者之和中位秒=flags["median_sum"]))
        if tag in more["results"]:continue
        reqs=cm.read(where,"requests.csv")
        events={k:{r["id"]:r for r in reqs if r["arm"]==k} for k in ROLES}
        for id_,r in events["agent"].items():
            event=dict(样本=caption,顺序=int(r["mixed_index"]),编号=id_,来源=r["source"],目标=TASKS[r["task"]],
                       问法=r["question"],候选数=r["eligible"],历史参考="history" in r["prompts"].split(","))
            for arm,title in ROLES.items():
                u=events[arm][id_]
                for a,b in [("判定","detected"),("交付","correct_delivery"),("自动","automatic"),("工具","selected")]:
                    event[title+a]=u[b] if b!="selected" else SHORT.get(u[b],u[b] or "无产物")
            selected.append(event)
    require(len(selected)==2053 and len(data)==85 and len(by_goal)==70,"wrong combined table sizes")
    by_id={r["编号"]:r for r in selected}
    require(len(by_id)==2053,"overlapping user cases")
    for key in by_id:
        for mode in ("DeepSeek 改进","DeepSeek 原调度"):
            for term in ("判定","交付","自动","工具","候选数","规划调用"):
                by_id[key][mode+term]=""
    for tag in more["results"]:
        for r in cm.read(D/"deepseek"/tag,"requests.csv"):
            if r["arm"]!="agent":continue
            q=by_id[r["id"]];sig=ds_notes.NAMES[tag]
            require(q["问法"]==r["question"] and not q[sig+"交付"],"misaligned evidence")
            for key,col in (("判定","detected"),("交付","correct_delivery"),("自动","automatic"),("工具","selected"),
                            ("候选数","eligible"),("规划调用","planner_calls")):
                q[sig+key]=r[col] if col!="selected" else SHORT.get(r[col],r[col] or "无产物")
    for mode,n in (("DeepSeek 改进",2053),("DeepSeek 原调度",966)):
        require(sum(bool(r[mode+"交付"]) for r in selected)==n,"incomplete decision table")
    for phase,title,names in [("joined","九类三组同序",ROLES),("factors","新样本四组实测",paired_notes.ARM)]:
        for arm,desc in names.items():
            panel=matched[phase]["result"]["delivery"][arm];score=panel["correct_delivery"]
            for goal,current in [("全部",score),*score["tasks"].items()]:
                def value(field):
                    v=panel[field]
                    return v["n"] if goal=="全部" else v["tasks"][goal]["n"]
                by_goal.append(dict(样本=title,流程=desc,任务=TASKS.get(goal,goal),请求=current["denom"],
                    任务命中=value("correct_task"),严格交付=value("correct_delivery"),自动完成=value("automatic"),
                    有二值图=value("binary_available"),交付率=current["n"]/current["denom"],
                    任务等权=current.get("by_task"),问法等权=current.get("by_question")))
    require(len(by_goal)==124,"full task table incomplete")
    tables={"summary.csv":data,"quality.csv":by_source,"tasks.csv":by_goal,"selection.csv":selected,"timings.csv":times}
    for file,rows in tables.items():csvout(root/file,rows)
    shutil.copyfile(FIRST/"coverage.csv",root/"coverage.csv")
def report_sections(f,d,old,web,matched,more):
    x=f["result"];p=x["primary"];m=p["checks"][0];g=f["explain"]["history"]
    pri=p["summary"]["agent"];fixed=p["summary"][m["best"]]
    a=pri["pooled"];b=fixed["pooled"];ci=p["bootstrap"]["best"]
    totals=readjson(C/"sources.json")
    evidence=f["evidence"];equal=evidence["equality"]
    scores=f["explain"]["components"];dev=d["result"]
    correct=coverage(d);s=correct["agent"];q=correct["rules"]
    v=old["main"]
    lines=["# 遥感变化监测的混合任务复验",
       "**本机 Qwen 主比较。"+headline(f)+"**",decision_text(f),
       "**追加 DeepSeek 对照。** "+ds_notes.decision("dsfresh",more),ds_notes.boundary(more),
       "![新样本的五类精度与目标交付对照](comparison.png)",
       "## 一　这条工作台链路在做什么",
       "同一个 RSPi 工作台项目接收匿名请求。首次规划只给中文描述和允许的输入字段名。本机 Qwen3-4B-Instruct-2507 判断用户要求哪一种产物。原工作台随后检查输入、候选工具与运行条件。若只有一个合法候选就直接执行。若仍有多个候选，模型可见工具能力和无标签特征，再返回工具选择。检测和交付核验使用原 MCP 工具及检查逻辑。没有把样本名、来源、真值或正确工具作为意图判断的输入。",
       "本机实验使用与工作台一致的项目、扩展、MCP 调用和原有 adaptive 入口。实验命令增加了冻结的批量输入与回执记录。日常问答沿用原调度。两条线均已移除 M3，输入按现有网格处理。未独立证明几何配准可靠。",
       f'首轮原调度只在 {v["n"]}/593 对图上有同网格输出，宏 F1 为 54.59%，最强尺寸固定组合为 58.49%。其中有的目标被理解为要求专门的概率数据，48 次双候选都选了 ChangeFormer。首轮结果原样保留在后半部分。复验在看到首轮结果后设计，无法将两批数字直接相减作为调度改进。',
       "只改了提供给规划模型的信息。说明二值变化范围、前后地类、耕地专项概率产品以及 13 波段多光谱的区别。预检后若仅剩 BiFA-SYSU 和 ChangeFormer-DSIFN 且优先级均衡，补充首轮 12 对同类同尺寸输入的历史成绩。没有按复验图逐张挑模型，没有训练或更改任何检测器与阈值。",
       "## 二　独立新样本与主比较",
       f'新样本来自 7 个公开来源，共 {x["n"]} 对、{sum(totals["parents"].values())} 个母图或独立图对。每个目标使用 10 种新说法。按相同匿名顺序独立运行三套调度，任务切换 {evidence["shuffle_switches"]} 次。646 对为 256 像素输入，每对独立运行 4 个固定模型。320 对为 512 像素，每对运行 3 个，合计 {equal["independent_controls"]:,} 次。12 种尺寸固定组合读取真实输出，每个方案对每对图只用一个模型。',
       "两轮共核对 3,118 张 RGB 输入的解码像素，未发现相同帧。Forest-Change 原测试划分的 33 对中，3 对共用某一帧，按事先写明的规则剔除。LEVIR-MCI 只用道路标签，未以建筑单项计分。没有道路变化的图也保留。公开来源中包含验证划分、原图原位窗口与重建图对。母图窗口同时重抽，未把每个窗口都当成独立地区。未能排除地理相邻性和权重训练成员重叠。",
       summary_table(x),
       "¹ 每行使用双方有同网格掩膜的交集。误判目标但有掩膜时照常计分。下界行使用所有图，将缺失结果的每个像素计错。缺失没有被当作无变化。区间是同一行双方 F1 差值的重抽区间，不能直接比较分母不同的两行。",
       f'主对照只按输入尺寸派发。事后最强的组合按 256 和 512 像素分别为 {label(m["best"])}。'
       f'每个来源合并 TP、FP 和 FN 后计算变化类 F1。综合地物和森林分别对两个来源等权，然后按五个目标各 20% 汇总。按来源分层、以母图配对重抽 5,000 次，种子 20261224，每次重新选择最强尺寸组合。有定义 {ci["included"]:,} 次。预定标准是差值 95% 区间下端大于零。',
       extra_line(f),
       "知道任务的固定表直接获得正确任务类别，两张表仅在 256 像素综合地物上不同。严格多数投票与平票也报变化各算一遍，取成绩更高的一种。多模型投票需要运行全部适配模型。与最强尺寸组合、最强固定任务表和最强投票的区间分别在各自的方案集合内重选。",
       data_table(f),
       f'主比较同一固定组合的误报为 {b["fp"]:,} 像素，漏报为 {b["fn"]:,} 像素。参考调度对应为 {a["fp"]:,} 和 {a["fn"]:,}。合并全部像素后，两者的 F1 分别为 {pc(b["f1"])} 和 {pc(a["f1"])}。大图和变化较多的来源对合并口径影响更大。',
       f'复核公开原始文件、输入次序和标签转换。966 对图中共有 {sum(readjson(C/"fresh/source-audit.json")["empty"].values())} 对的参考掩膜为空，全部保留。相同来源内合并像素统计时，这些图上的误报也计入。',
       semantic_text(f),
       "## 三　任务识别、候选与有效交付",
       delivery_line(f),delivery_table(f),
       "按目标交付要求任务、操作和所需产物都相符，并且交付物实际通过原流程的文件核验。待复核的有效结果算交付，只有状态为完成的正确交付才算自动完成。目标识别正确仍可能选错所需产物。文件可读取也不能证明其内容正确。",
       per_task(f),question_table(f),
       "按问题统计时，对每一种中文问法，分别计算两套流程在该问法下的交付率，再比较高低。同一问法反复搭配不同图像，不能视为同等数量的独立用户问题。交付和像素精度是两个不同的判据。",
       selected_line(f),matched_line(f),matched_line(f,"rules"),
       "### 在相同输入上分解差值",
       f'首轮混排序列中最前的 12 对 256 像素综合地物图，BiFA-SYSU 合并 F1 为 {pc(g["reference"]["f1"][BIFA])}，ChangeFormer-DSIFN 为 {pc(g["reference"]["f1"][CF])}。共使用已有的 24 次固定预测，每次去掉一对重算，前者有 {g["positive"]}/12 次更高，差距在 {diff(g["smallest"])} 至 {diff(g["largest"])} 个百分点之间。这检查了参考表的稳定性，不能替代新样本结果。',
       components_text(f),
       "表中两次中间替换只在已有的合法双候选处使用固定模型的独立实测计数。顺序拆分仅用新旧调度均有掩膜的请求，未用新的语言模型调用单独检验每个因素。若换一个拆分顺序，分段贡献会改变。新覆盖到的请求另在交付表统计。",
       *paired_notes.notes(matched),
       "## 四　混合条件是否改变结论",
       table(["范围","参考调度","最强尺寸固定","差值（百分点）","各自的最强组合"],
        [[METRICS[r["metric"]],pc(r["agent"]),pc(r["fixed"]),diff(r["gap"]),label(r["best"])]for r in p["checks"]]),
       "此处按每个条件重新确定最强固定组合。主比较仍是第一行。其余行用于解释目标权重与尺寸的影响。",
       fixed_choice(x),
       "## 五　原方案九类回测与首轮分批对照",
       f'按统一匿名键将 593 对 RGB 图与 494 组扩展观测交织，在工作台连续处理 {dev["contacts"]:,} 条，切换任务 {d["evidence"]["shuffle_switches"]} 次。参考调度逐条调用本机模型，原调度和关键词使用同一组问题及输入在首轮两个批次中各自执行的记录，各自相对次序保留。这里有 12 对来自历史参考表，属于开发回测。不能算作 1,087 条全新的独立验证。',
       delivery_line(d)+f'九类任务等权时参考调度交付率为 {pc(s["by_task"])}，关键词为 {pc(q["by_task"])}。',delivery_table(d),per_task(d),question_table(d),
       selected_line(d),summary(dev),
       "上面的精度比较只使用其中 593 对 RGB 图。以下四类分别给出可评分数 / 请求数及该流程可评分区域的变化类 F1。分母不同时不能把 F1 差异直接解释成检测模型的变化。",
       sensor_table(d),
       "多光谱城市变化观测由母图切窗，滑坡样本只有同一事件的四个窗口，部分火烧迹地与训练地区重叠。不同传感器的目标、网格和有效像素定义不同，这些分数不与五类 RGB 宏 F1 合并。",
       "## 六　实际调用和复算",
       route_table(f),
       f'上表记录独立复验。工具耗时含预检。多任务并行、冷启动和进程驻留会影响计时。不能把少调用检测器等同于整条链路更快。参考调度、原调度、关键词的 RGB 可用结果与相同工具的独立固定推理逐像素一致，核验数量依次为 {equal["identical_agent"]}、{equal["identical_original"]}、{equal["identical_rules"]}。',
       table(["复验项目","工作台任务号","运行批次"],[[TITLES[k],v["task"],v["batch"]]for k,v in web.items()]),
       "复验运行前的清单 SHA-256 为 `"+evidence["analysis"]+"`。点估计用整数混淆计数重新计算，主区间还用母图抽取次数矩阵独立计算。接口检查第一次在汇报零次数动作时失败，已保留该次原始记录，修正报告后按原九条重新检查，未计入评分。",
       "## 七　DeepSeek、规则型 Agent 与单模型补充对照",
       "\n".join(("#"+ln if ln.startswith("#") else ln) for ln in ds_notes.report(more).splitlines()[1:]),
       "## 八　首轮结论与复验的关系",
       "以下保留复验设计前的结果和讨论，文中的 Agent 指原调度，主批次指最初 593 对图。首轮的对应问题、拆分结果和失败项继续保留。"]
    original=(FIRST/"report-detail.md").read_text(encoding="utf8").splitlines()
    lower=[]
    for line in original:
        if line.startswith("!["):continue
        lower.append("#"+line if line.startswith("#") else line)
    return "\n\n".join(lines)+"\n\n---\n\n"+"\n".join(lower)+"\n"
def assemble():
    require(not (OUT/"published.json").exists(),"avoid overwriting registered report")
    plan=check_frozen()
    first=read_old()
    check_both(D,5000)
    verify_paired.read_all(D,5000)
    matched=paired_notes.load_matched()
    other={mode:paired_publish.proof(mode)for mode in paired_publish.TITLES}
    web={name:proof(name)for name in ("nextprobe","nextcontrol","nextbase","nextagent","nextmix")}
    for tag in PHASES:contribution.prepare(tag)
    docs={k:packaged(k) for k in PHASES}
    for z in docs.values():
        for name,row in z["evidence"]["web"].items():
            expect=(web|first["web"])[name]
            require(row=={k:v for k,v in expect.items() if k!="session"},"publication mismatch "+name)
    for name,r in web.items():
        require(r["batch"]==readjson(C/(name+".json"))["batch"],"wrong archived task")
    f=docs["fresh"];dev=docs["development"]
    require(f["result"]["n"]==966 and dev["result"]["contacts"]==1087,"inputs")
    OUT.mkdir(exist_ok=True)
    for phase in matched.values():
        for mode,row in phase["evidence"]["web"].items():
            require(row=={k:v for k,v in (web|other)[mode].items() if k!="session"},"different matched report "+mode)
    ds_usage.build()
    extra_recount.run(D,5000)
    additions=ds_notes.load_all()
    newer={name:ds_readback.proof(name) for name in ds_readback.TITLES}
    newer["tinyfixed"]=fixed_publish.proof()
    all_records=first["web"]|web|other|newer
    require(len(all_records)==21 and len({v["task"] for v in all_records.values()})==21,"incomplete workbench reports")
    for tag,doc in additions["evidence"].items():
        refs={tag:doc["web"]} if tag in ("tinyfixed","dsprobe") else doc["web"]
        for mode,row in refs.items():
            require(extra_recount.cleaned(all_records[mode])==row,"different supplemental job "+mode)
    ds_notes.write(additions)
    export_tables(OUT,docs,matched,additions)
    figure(OUT/"comparison.png",f)
    evidence=dict(first=filehash(FIRST/"audit.json"),snapshot=plan["snapshot"],confirmation=plan["followup"],paired=plan["additional"],workbench=extra_recount.cleaned(all_records),
       deepseek=plan["deepseek"],specialist=plan["specialist"],
       programs={n:filehash(D/n) for n in ("confirm_eval.py","confirm_math.py","verify_followup.py","contribution.py","paired_notes.py","paired_math.py","paired_score.py","verify_paired.py","protocol/PAIRED.md",
          "provider_math.py","ds_notes.py","policy_compare.py","extra_recount.py","verify_ds.py","fixed_math.py","ds_usage.py",
          "protocol/POLICIES.md","protocol/PROVIDER_RECOUNT.md","protocol/BUILDING_FIXED.md","protocol/DEEPSEEK.md",
          "confirm_chart.py","confirm_summary.py","confirm_notes.py","confirm_reader.py","protocol/ATTRIBUTION.md","protocol/FOLLOWUP.md")})
    key=hashlib.sha256(json.dumps(evidence,sort_keys=True).encode()).hexdigest()[:16]
    save(OUT/"evidence.json",evidence);save(OUT/"audit.json",extra_recount.cleaned(dict(first,followup=docs,paired=matched,supplements=additions)))
    full=report_sections(f,dev,first,web,matched,additions)
    (D/"组会摘要.md").write_text(ds_notes.memo(paired_notes.insert_memo(memo(f,dev,first),matched),additions),encoding="utf8")
    message="本机 Qwen 主比较。"+headline(f)
    more=[ds_notes.decision("dsfresh",additions),ds_notes.boundary(additions),ds_notes.keyword(additions),
       ds_notes.mixed(additions),ds_notes.single_line(additions),ds_notes.cost(additions),extra_line(f),delivery_line(f),matched_line(f),selected_line(f),
       paired_notes.factor_title(matched),paired_notes.joint_title(matched),
       "首轮原调度在 573/593 对图上的宏 F1 为 54.59%，最强尺寸固定为 58.49%。第二轮在看到首轮问题后设计，完整记录在附表中。"]
    how=["七个公开来源，五类目标。新图 966 对，新问法 50 种，任务切换 713 次。各流程收到相同问题和输入。规划仅补充产物说明与 12 对历史样本的汇总表现，保留原始检测器。",
       "按来源合并计数并对五类目标等权。主对照是 12 种方案中最强的尺寸固定组合。按母图分层配对重抽 5,000 次，每次重新选优。"]
    risks=["需要用户给出监测目标。待复核的有效交付和自动完成分开报告。不同传感器不合并像素成绩。",
       "重复问法与相邻地区有相关性。尚未排除与模型训练区域重叠。工作台未单独验证几何配准。九类回测只用于解释和功能验证。"]
    files=["summary.csv","quality.csv","coverage.csv","selection.csv","tasks.csv","timings.csv","comparison.png","evidence.json","audit.json"]
    save_publication(OUT,key,message,more,how,risks,files,full,
       f"已核验 21 份运行报告、3,118 张 RGB 输入、5,728 次独立固定模型推理及 3,083 个 TinyCD 窗口。汇总批次 {key}。","遥感 Agent · 混合变化监测独立复验")
    print(key,message,*more,sep="\n")
if __name__=="__main__":assemble()
