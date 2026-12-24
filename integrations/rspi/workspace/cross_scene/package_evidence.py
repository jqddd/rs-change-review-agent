"""Compact, local-only packet, excluding weight files, private filesystem paths and images."""
from briefing import FOLDER,D,ROOT,check,load,save,sha
from verify_mixed import check_workbench
from collections import Counter
from pathlib import Path
import re,os,shutil,subprocess,sys,tempfile,zipfile,json
PACK=D/"变化监测-独立复算.zip"
README="""# 混合变化监测的独立复算

先看 [组会摘要](组会摘要.md) 和 [DeepSeek 与规则型 Agent](DeepSeek与规则调度.md)。[固定流程对照](固定流程对照.html) 可以按任务或模型检查 12 套固定组合。[独立复验](独立复验.html) 提供本机组的分项成绩。打开 [首轮交互报告](变化监测实测.html) 可以切换参照和检查首轮的每条请求。也可以阅读 [完整中文报告](report-detail.md) 和 [图表](comparison.png)。所有数字来自本机 RSPi 工作台。包内只含汇总、单次请求记录、整数混淆计数和复算程序，没有原始影像或模型权重，不会访问网络。独立复算检查的是已有预测的计分、覆盖和文件一致性。重新运行检测器仍需原工作区。

### 配准步骤

[工作台 M3 调用核验](M3移除核验.md)覆盖原始功能测试与混排、规则、单模型对照。压缩包内的复算程序可以核对各工具的计数、批次与汇总。逐条核验实际调用链需要原工作区保存的回执。

## 快速复算

解压后在该目录执行以下任一命令。第一条只用 Python 3.10 及以上的标准库，第二条另需 NumPy。

```sh
python3 -B verify_pack.py
python3 -B verify_pack.py --bootstrap
```

使用 `python3 -B recount.py` 可列出逐项敏感性结果。首轮随机种子为 20261223，第二轮为 20261224。两轮各做 5,000 次配对重抽按来源分层、按母图分组，每次重新选择 12 个固定组合里宏 F1 最好的一个。

## 第二轮与首轮的关系

[复验方案](FOLLOWUP.md)在首轮结果可见后确定，修改了模型收到的产物说明和需要二选一时的历史参考。首轮中 12 个参考请求生成一张固定的汇总表。不根据复验的标签、数据源或样本编号选工具。对照和规划程序由同一项目中的实际命令调用。主指标是在影像网格可比的 RGB 样本上比较五类等权宏 F1。把多光谱、雷达等四类输入加入队列时，只比较九类的交付情况，另列各自像素成绩。

- `fresh-*` 是 966 对新图和 50 种新问法的对照。森林有两个来源，各占该目标一半权重。原版、参考调度、关键词的输入顺序完全相同。所有固定模型另行推理。
- `development-*` 是 1,087 条九类合并回测。参考调度一次混排，原版与关键词使用首轮两批独立混排的同一请求。12 个参考样本也在回测中。只有其中 593 对 RGB 输入参与五类宏 F1。
- 每组的 `counts.csv` 记录所有固定流程和各实际可用掩膜的整数计数。未产出的结果不填入，`requests.csv` 保留所有交付失败、选模、复核和计时信息。原调度记为 original，参考调度为 agent，关键词为 rules。contract_bifa 和 contract_cf 是在相同候选集合上只替换最后选择的反事实分析。它们没有额外运行语言模型。
- 每组的 `results.json` 包含主比较 primary、缺失像素全错的极端下界 lower、新旧调度共同输出 matched、与关键词共同输出 keywords 以及各类交付情况 delivery。只在各自相同的分母上比较。每组的 `evidence.json` 含输入、输出、工作台任务与文件摘要。
- [辅助分析](ATTRIBUTION.md)与两份 `contribution.json` 记录按不同问法的胜负、漏交与错交、替换选择的描述性拆分、扩展任务有效像素和各次运行计时。
- `history.json` 可从首轮决策与整数计数重算。两份批次的问法、样本集合、交付、抽样单元和任务切换次数均可复查。`analysis-lock.json` 是当时冻结的文件摘要。涉及原图、代码环境与工作台私有目录的文件没有打包，无法只用此包验证原始影像或推理过程。
- `python3 -B verify_followup.py --bootstrap` 单独复算第二轮，用按母图重复次数矩阵加权的方法再次检验主区间。默认的 `verify_pack.py --bootstrap` 已包含这一步。

## 补充的完整运行

[同序对照与四组方案](PAIRED.md)在新图的首次模型调度前登记。四组对照沿用原来两组并实际重跑两组。九类同序对照沿用参考调度，并重跑原版和关键词。未增加独立样本数量。

- `factors.csv` 对应同批 966 对的四组完整实测。base 为原调度，guide 仅加产物说明，memory 仅加历史成绩，both 两项都加。共同精度仅用四组全有掩膜的样本。计数为空表示未产出。全部交付率使用完整请求数。
- `joined.csv` 对应 1,087 条九类同序实测，三组均为同一顺序。旧的分批对照仍在 `development-requests.csv`。两份 CSV 中的参考调度是同一次执行。
- `factors-results.json` 和 `joined-results.json` 是两张表的独立统计。相应的 `*-evidence.json` 包含工作台登记号和运行摘要。脚本 `verify_paired.py` 按组重算交付和候选选择，再以母图抽样次数矩阵独立检查四组的差值区间。

## 追加的 DeepSeek、规则型 Agent 和固定单模型

- [调用范围](DEEPSEEK.md) 给出授权和数据限制。[报告更正](DS_READBACK.md) 记录试跑的发布修复。数据集、模型和正式任务保持原样。
- `dsfresh-*` 和 `dsbase-*` 复用同一批 966 条新图，依次为改进调度和原调度。`dsmix-*` 是同序重跑九类回测的 DeepSeek 结果。每组请求表中 agent 为 DeepSeek、original 为相同配置的本机 Qwen、rules 为关键词规则型 Agent。九类的初版规则来自分批档案，单队列规则见 `joined.csv`。两批用户问题、像素目标和模型调用均在同一 RSPi 项目登记。
- `sample100-*` 与新图前 100 条完全重叠。这里的 deepseek、agent、original、rules 依次是 DeepSeek 改进、本机 Qwen 改进、Qwen 原版和关键词。复算脚本逐例核对中途交付的数字，未把这一组再次记入总数。`usage.json` 每一单位代表人民币一亿分之一元。只有公开汇总用量和保守估算，不包含账单详情、密钥或语言模型回复。
- [单模型补充](BUILDING_FIXED.md) 使用 TinyCD 处理两批全部 1,559 对 RGB 图。`single-counts.csv` 每格顺序为 TP/FP/FN/TN。原生输入共执行 3,083 个 256 像素窗口。各组共同掩膜和森林对照见 `single-results.json` 与 `agent-comparisons.json`。两种尺寸都采用同一建筑权重，512 像素图在原网格上切四块。
- [规则调度](POLICIES.md) 和 [共同输入核对](PROVIDER_RECOUNT.md) 说明离线组合的限制。`schedule-*` 的 agent 和 mix 指本机 Qwen 两批，dsfresh 和 dsmix 指 DeepSeek 两批。合成策略只复用真实预测。它们没有另行运行，也没有产生真实节费。`forms.json` 只含匿名问题、输入类型、原有规则和程序摘要。
- `python3 -B extra_recount.py` 单独验证上述结果。可追加 `--bootstrap` 检查区间。两项均已纳入统一复算。脱敏文件移除了用户会话标识，原始任务与运行编号可在原工作台核验。

## 首轮文件如何对应

- `summary.csv` 与 `quality.csv` 是两次五类指标汇总，`tasks.csv` 包括新样本四组、九类同序和分批交付，`coverage.csv` 保留 18 类接口检查。
- `counts.csv` 每个共同样本、每项策略一行。tp、fp、fn、tn 分别是真阳性、误报、漏报、真阴性。parent 表示重抽时一同保留的母图编号。相同来源内先合并像素混淆计数。综合地物取 land256 和 land512 的 F1 等权平均，再对道路、综合地物、地类语义、森林和耕地五类等权平均。
- `totals.csv` 与 `by_source.csv` 提供全部固定组合、已知任务表、两种投票和 Agent 的原始比例。fixed_01 至 fixed_12 来自四个 256 模型和三个 512 模型的笛卡尔积。第一维依次为 BiFA-SYSU、ChangeFormer-DSIFN、MCI-Road、ForestChat，第二维依次为 BiFA-DSIFN、BiFA-CLCD、MambaSCD-SECOND。固定表 table_bifa 和 table_cf 均获得正确任务类别。
- `worst_bound_counts.csv` 仅在出现缺失时提供。把缺失掩膜中全部像素按错误计数，用来计算极端下界。该文件不能代替真实预测。
- `decisions.csv`、`rules.csv`、`questions.csv` 与 `matched_rule_counts.csv` 用于复核具体目标、关键词对照和共同样本质量。自动完成、按目标交付、实际有产物、有二值掩膜是不同条件。
- `ranking.json` 和 `CHOICE.md` 说明保留意图判断时，最后一步候选排序能改变多少结果。`python3 -B selection_effect.py` 会从相同的共同样本和选模记录重算这份说明。
- `generic-*.csv` 为同一通用问题的独立运行。除综合地物外，原有标签只覆盖任务正类，因此这里只能检查目标信息隐藏后的重合度。
- `sensors-*.csv`、`sensorcheck-*.csv` 分别是多传感器真实推理和关键词对照。`requests.csv` 将两个批次的交付情况合并。先后两批共 1,087 个请求，分别混排，像素 F1 不跨传感器汇总。
- `cases.csv` 是 18 个主请求、17 个措辞变化、2 个补充操作和 6 个反例。该表区分操作、输出要求和实际交付。
- `replay-*.csv` 和 `RECOVERY.md` 只对应探索性调度重放，不属于独立在线试验。保留初次失败与重复调用。主比较不使用重放结果。
- `input-audit.json`、`sources.json`、`deployment.json` 与 `receipts.json` 含可追溯编号与摘要。全部原生文件在原工作台按任务编号留存。文件哈希用于检查内容一致性，不代替对来源或代表性的审查。

首轮的 593 对图来自公开测试资源及公开预览。地理独立性和检测权重完整训练名单无法完全核实。实验未调用独立配准，不宣称任意新区域有相同收益。
"""
def build():
    published=load(FOLDER/"published.json")
    check_workbench(["check","all","control","mixed","generic","sensors","sensorcheck","overview"])
    z=load(FOLDER/"audit.json");web=z["web"]
    main=D/"metrics/monitoring"/web["mixed"]["batch"]
    with tempfile.TemporaryDirectory(dir=D/"metrics") as tmp:
        t=Path(tmp);stage=t/"files";stage.mkdir()
        def include(src,name=None):
            dest=stage/(name or src.name)
            check(src.is_file() and not dest.exists() and src.resolve().is_relative_to(D) and dest.parent==stage,"unexpected source")
            shutil.copyfile(src,dest)
        import extra_recount
        extra_recount.pack(D,stage,include)
        include(D/"metrics"/"no-m3.json")
        text=(D/"M3移除核验.md").read_text(encoding="utf-8").replace("(metrics/no-m3.json)","(no-m3.json)")
        (stage/"M3移除核验.md").write_text(text,encoding="utf-8")
        include(D/"变化监测实测.html")
        for name in ("独立复验.html","组会摘要.md","verify_followup.py","confirm_math.py","contribution.py"):
            include(D/name)
        include(D/"protocol/FOLLOWUP.md")
        include(D/"protocol/ATTRIBUTION.md")
        include(D/"protocol/PAIRED.md")
        include(D/"paired/lock.json","paired-lock.json")
        include(D/"verify_paired.py")
        include(D/"paired_math.py")
        for phase in ("factors","joined"):
            for suffix in (".csv","-evidence.json","-results.json"):
                include(D/"paired"/(phase+suffix))
            check(load(D/"paired"/(phase+"-results.json"))==z["paired"][phase]["result"],"different paired report")
        next_dir=D/"confirmation"
        for name in ("analysis-lock.json","history.json","repeated-frames.json"):
            include(next_dir/name)
        include(next_dir/"sources.json","new-sources.json")
        include(next_dir/"fresh/source-audit.json","fresh-source-audit.json")
        for phase in ("fresh","development"):
            base=next_dir/phase
            for name in ("counts.csv","requests.csv","results.json","sensitivity.csv","contribution.json"):
                include(base/name,phase+"-"+name)
            if phase=="development":include(base/"sensor.csv","development-sensor.csv")
            receipt=load(base/"evidence.json")
            # Session IDs are not part of the independent measurements.
            for item in receipt["web"].values():item.pop("session",None)
            save(stage/(phase+"-evidence.json"),receipt)
            check(load(base/"results.json")==z["followup"][phase]["result"],"summary does not match "+phase)
        for name in ("report-detail.md","comparison.png","coverage.csv","tasks.csv","timings.csv","quality.csv","summary.csv","selection.csv"):include(FOLDER/name)
        for name in ("counts.csv","totals.csv","by_source.csv","rules.csv","decisions.csv","questions.csv","matched_rule_counts.csv",
             "replay-decisions.csv","replay-counts.csv","independent.json","scale.json"):
            include(main/name)
        if z["main"]["missing"]:include(main/"worst_bound_counts.csv")
        for name in ("MIXED.md","COSTS.md","RECOVERY.md","ROBUSTNESS.md","SENSORS.md","CHOICE.md","READBACK.md"):include(D/"protocol"/name)
        for name in ("recount.py","verify_pack.py","recovery_policy.py","selection_effect.py"):include(D/name)
        for name in ("deployment.json","sources.json","input-audit.json"):include(D/"metrics"/name)
        for job in ("generic","sensors","sensorcheck"):
            source=D/"panels"/web[job]["batch"]/"report"
            include(source/"quality.csv",job+"-counts.csv")
            include(source/"summary.csv",job+"-summary.csv")
        include(D/"metrics/combined/requests.csv")
        include(D/"metrics/combined/repeated.csv")
        save(stage/"ranking.json",z["ranking"])
        include(D/"metrics/intent/cases.csv")
        save(stage/"request-rates.json",{k:z["pool"][k] for k in ("combined","rgb","sensor","by_task")})
        workbench=load(FOLDER/"evidence.json")["workbench"]
        check(len(workbench)==21 and set(web)<=set(workbench),"missing extra workbench entries")
        save(stage/"receipts.json",dict(workbench={job:{f:r[f] for f in ("task","batch","utc","report_sha256","artifacts")} for job,r in workbench.items()},
             overview={k:published[k] for k in ("batch","task","reportHash")},control=z["main"]["fixed"],agent=z["main"]["agent"]))
        (stage/"README.md").write_text(README,encoding="utf8")
        for p in stage.iterdir():
            if p.suffix==".png":continue
            text=p.read_text(encoding="utf-8-sig")
            check(not re.search(r'"session"\s*:\s*"[a-zA-Z0-9-]{15,}',text),"session identifier in "+p.name)
            check(not re.search(r"(?<![A-Za-z0-9])sk-[a-zA-Z0-9_-]{20,}",text),"credential pattern in "+p.name)
            check(not any(k in text for k in ("/Users/","/private/","wxid_","xwechat_files","Authorization:","Bearer ",".codex/","/Library/Containers/")),"private path in "+p.name)
        (stage/"CHECKSUMS.sha256").write_text("".join(f"{sha(p)}  {p.name}\n" for p in sorted(stage.iterdir())),encoding="utf8")
        archive=t/"packet.zip"
        with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED) as fs:
            for path in sorted(stage.iterdir()):
                info=zipfile.ZipInfo(path.name,(2026,12,24,0,0,0))
                info.external_attr=(0o100644<<16)
                fs.writestr(info,path.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=8)
        target=t/"extract";target.mkdir()
        with zipfile.ZipFile(archive) as fs:
            check(fs.testzip() is None and all(Path(name).name==name for name in fs.namelist()),"archive contents")
            fs.extractall(target)
        logs=[]
        for flags in (["-I","-B","-S","verify_pack.py"],["-I","-B","verify_pack.py","--bootstrap"]):
            logs.append(subprocess.check_output([sys.executable,*flags],cwd=target,text=True))
        check(not PACK.exists() or sha(archive)==sha(PACK),"existing packet differs")
        if not PACK.exists():os.replace(archive,PACK)
        evidence=dict(sha256=sha(PACK),size=PACK.stat().st_size,files=len(list(target.iterdir())),runs=logs)
        save(D/"metrics/packet.json",evidence)
        print(PACK.name,evidence["size"],evidence["sha256"])
        print(logs[1])
if __name__=="__main__":build()
