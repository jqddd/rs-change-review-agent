# 遥感变化自适应复核 Agent：AI 工作交接

更新日期：2026-12-08。本文记录已核验的项目状态；发布位置为协作仓库的
`codex/lagent-mcp-agent` 工作分支。具体提交与本机差异以 Git 实际状态为准，不能只查看 main。

## 1. 项目目标与用户的工作范围

老师要求按模块建设可扩展的遥感算法库，通过 MCP 提供工具，由 Agent 根据任务、
输入条件和执行证据调度。场景 C 是“从固定变化检测到自适应质量闭环”：

双时相影像 → 输入/质量/错位检查 → 必要的处理和重检 → 首次变化检测 → 结果诊断
→ 根据证据接受、调用备用模型/局部复核或停止转人工 → 输出 Mask、有效区、统计和执行证据。

最终要交付两个结果：可扩展、可运行的场景 Agent 系统；通过公平实验回答它相比
固定流程、规则调度的实际优势和需求。不能将工具能调用、流程完成或工具数量
直接当作精度提升、泛化能力或 LLM 调度收益的证明。

用户当前主要负责变化检测模块，与负责其他模块的同学协作。最初复现了
Change-Agent/MCI，并逐步扩展到 T01–T18、MCP、登记库与建筑变化选模实验。
原项目：https://github.com/Chen-Yang-Liu/Change-Agent
协作仓库：https://github.com/jqddd/rs-change-review-agent

## 2. 本机、版本与运行环境

- 项目根目录：`D:\AIProjects\Change-Agent`，Windows 本机，RTX 4060 Laptop 8GB。
- 交接时当前分支：`codex/lagent-mcp-agent`。
- 本次发布前曾有大量未提交修改和未跟踪文件，包含累计多轮工作。接手先核对工作
  分支最新提交与 Git 状态，不执行 reset/clean 或覆盖目录。权重、数据、环境和
  可重生成的大批预测文件不纳入 Git，不能假定 clone 就具备完整推理与逐像素复算条件。
- Agent 环境：`agent_runtime/.venv`；原 Conda 环境：`D:\Anaconda3\envs\change-agent`。
- 算法分别使用 `mcp_services/<runtime>/.venv`，部分服务复用环境，准确映射见
  `configs/agent/services.json`。不要把全部依赖混装进一个环境。
- Agent 环境并不包含全部数值库，例如不能默认假定已装 NumPy。量化评估主要使用
  `mcp_services/domain_review/.venv`，模型由脚本启动相应推理环境。
- 真实 LLM 使用 DeepSeek + 原仓库 Lagent ReAct。Key 通过环境变量、本机 Windows
  凭据管理器或隐藏输入读取，见 `agent_framework/credentials.py`。不要打印或导出 Key；
  换机器/用户后单独配置。最新模型精度实验没有调用 LLM，不需要 Key。

## 3. 当前数量：口径不能混淆

以 `configs/agent/services.json` 和 `configs/registry/manifest.json` 为准：

- 28 个 MCP 服务、62 个注册工具。按登记状态，60 个可运行，2 个阻塞。
- 42 个变化检测及相关分析工具、11 个场景处理/复核工具、9 个数据与调度辅助工具。
- 35 个规范模型/方法条目：22 套可运行神经模型权重配置、11 个无学习权重的方法、
  2 个阻塞条目。22 套权重不等于 22 种架构。
- 阻塞项：Landslide4Sense 缺权重；ChangeMamba-BRIGHT 的公开权重与当前图结构不匹配。
- 52 条数据资源、94 条调研模型/方法记录；23 组数据源有实际评分记录。
- 已发布登记库共有 131 条评价、272 条关联。数据源数量包含不同证据范围，不等于
  23 个完整、严格独立测试集，也不代表 T01–T18 均已完成同等充分的精度验收。

新增测试不增加模型数量；MCP 工具也包括检查、查询、统计和后处理，不能全部叫模型。

## 4. 代码阅读顺序及调度的真实边界

先读这些文件：

1. `docs/mcp-agent.md`、`scripts/run_mcp_agent.py`：统一入口和运行参数。
2. `agent_framework/lagent_agent.py`：系统提示、ReAct 协议与实际 LLM 调用。
3. `agent_framework/mcp_bridge.py`：MCP 发现、参数/结果校验、调用与执行记录。
4. `configs/agent/services.json`、`mcp_services/*/server.py`：服务、工具和运行环境。
5. `agent_framework/tool_selection.py`：T01–T18 的输入兼容候选筛选。
6. `agent_framework/domain_registry.py`：登记库和建筑证据路由。
7. `agent_framework/building_review.py`：建筑选模、执行与一次备用复核。
8. `agent_framework/scene_review.py`：受约束的场景 C RGB256 工作流。
9. `algorithms/`、相应服务 backend：模型/算法实现。`Multi_change/` 是原 MCI 工程。

三个入口不要混为一谈：一般问答由 LLM 根据提示和工具描述组织调用；
`--review-building` 是代码实现的证据路由；`--review-scene` 是带输入处理的受控流程。
后者当前限定原生 RGB256、全有效像素网格，不是所有模态的完整自主闭环。

`frontend/test-replay/` 是已有测试问答和工具执行回放页面。回放不等于即时调用；
早期开发用例有合成影像，不能把调用/坐标检查通过当真实遥感精度证据。
真实标注评估另见 `reports/labelled-task-coverage/` 和下面两批最新结果。

建筑路由实际顺序：检查输入 → 筛可运行、任务/模态/尺寸兼容的候选 → 查询同数据域、
同权重、同参考协议的验证证据 → 按参考 F1 降序、耗时次序排序。
默认要求参考样本至少 8 个、F1 至少 0.50；它是工程门槛，不是单图正确率。
参考不足、协议不可比或输入不满足要求时默认转人工；试运行需要显式开启。
主结果全背景、全前景、失败等情况下最多尝试一个合格备选；全背景也可能是真实无变化，
现有触发规则曾导致大量无谓复核。非退化 Mask 也只代表候选可交付，不保证预测正确。

`rs_match_dataset` 只比较亮度、对比度、熵、纹理等统计距离，不能确认数据集身份。
建筑路由按调用方传入的 `dataset_id` 查询证据，不会直接拿统计匹配第一名当真实来源。
T01–T18 已有兼容筛选，但未全部建立经过充分验证的最优模型调度。

## 5. 已完成的主要实验与结论

### 5.1 Agent 与固定/规则策略

阅读 `docs/domain-review.md` 及以下完整记录：

- `reports/building-selection-20261207/seven-candidates-v1/`：早期 224 对开发/复验影像，
  七配置 1,568 次实际推理；第二版 LLM 176 案例中 175 完成、1 次网络失败。
- `reports/building-external-20261208/frozen-v1/`：56 个开发参考裁片、128 个新增外部验收
  裁片，七配置 1,288 次实际推理、128 个真实 DeepSeek/Lagent 案例、512 条策略记录。

新外部试验比较固定 TinyCD、开发参考选出的最佳固定模型、规则和 LLM。
模型观察使用有指纹校验的真实预测回放，不是每个 LLM 案例重新加载 MCP 网络；
实际 MCP 调用曾单独验收。不得将回放耗时称作新鲜部署端到端实测。

本轮 LLM 与规则在主选择、接受集合、调用次数上逐案例相同，没有证明额外收益。
固定策略各交付 113/128 个候选、各调用模型 113 次；规则/LLM 各交付 12/128、
各调用 214 次。全背景触发备选并转人工的问题明显。不要重写成 Agent 优于固定流程。

### 5.2 官方原数据域核对 + 同实现外部复验

目录：`reports/official-baselines-20261208/full-v1/`。
脚本：`prepare_official_building_data.py`、`evaluate_official_building_baselines.py`、
`validate_official_building_baselines.py`、`compare_official_baseline_versions.py`，均在 `scripts/`。

七套建筑配置、C16 另分整图/裁片，合计八协议。完成 13,041 次原域、1,024 次外部
推理，共 14,065 次。64 个原测试路径数值核对样例均无 Mask 差异；所有保存的二值
Mask 已复算。36 项原工具/算法回归 + 6 项预处理回归通过，相关登记库/路由 13 项通过。

原数据域前景 F1：TinyCD-LEVIR 91.066%、TinyCD-WHU 91.742%、BIT 89.941%、
ChangeFormer 90.400%、MCI 建筑 90.110%、C16 整图 91.359%/裁片 91.078%、
DDPM-CD 90.867%。MCI 三类 mIoU 86.545%，不可与建筑前景 F1 混为同一指标。

重要边界：WHU 为已核验的公开镜像测试分包，原作者分包和训练图版本未独立恢复；
BIT、ChangeFormer、C16 的公开配置用过 test 做验证或选权重，不能称为严格盲测。
DDPM 固定每对 seed=0，不保证重现原测试脚本连续随机流。MCI 此次不测 caption 指标。
LEVIR-CD test.zip 的 MD5 已核验，128 对 1024 原图完整裁为 2,048 个无损窗口。

本轮修正了 MCI、C16、DDPM-CD 的连续 NCHW 内存布局；旧结果保留其历史版本。
DDPM 原非连续布局会改变固定种子噪声和像素对应关系。修正后原域正常、外域低分
的现象仍然存在。不要把所有旧报告直接当成当前实现成绩。

### 5.3 最新四域迁移筛查

目录：`reports/building-generalization-20261208/frozen-v1/`。
已完成，无模型推理任务待跑：

- 八套专用建筑配置（七套 + Changer）及 AnyChange/SAM ViT-B 类无关候选基线。
- LEVIR-CD、WHU、S2Looking、ValaisCD-Sion 各 64 裁片。
- 2,176 份裁片预测记录：复用已验收预测 1,280 份；实际新模型对推理 832 次。
  Changer 的一次 1024 整图推理对应两个计分窗口，不能把窗口数当整图调用数。
- `summary.json`、`validation.json`、`cohort-diagnostics.json`、`registry-publication.json`、
  `registry-regression.json`、`transfer-f1.png/svg` 保存完整结果和验证。

结论：尚未发现能跨这四域稳定保持高 F1 的配置。MCI→WHU F1 71.33%，有一定
单向迁移能力，但 S2Looking/Sion 只有 4.75%/14.46%；Changer 在其训练域
S2Looking 为 62.65%，外部 LEVIR 为 29.16%。ChangeFormer 在 Sion 为 40.27%，
在 S2Looking 为 0%。TinyCD-WHU→LEVIR 为 34.02%，迁移不对称。

AnyChange 的候选并集 F1，按 LEVIR/WHU/S2Looking/Sion 顺序为
20.18%/20.69%/19.74%/1.25%。召回约 57.7%/67.9%/63.6%/72.5%，
精确率约 12.2%/12.2%/11.7%/0.63%。覆盖候选不等于准确建筑检测。

该轮仍有限制：样本已在此前研究中看过，是探索筛查，不是新盲测；每域仅 64 裁片，
Sion 只有 7 个正裁片。MCI 与 LEVIR 源数据关系未排除，其 LEVIR 高分不计作外部
泛化。训练域属性按检查点单独判断，不等于整个模型池的共同独立验收集。
Changer 保留真实 1024 父图上下文，只测 LEVIR/S2Looking；WHU/Sion 明确不支持，
不把 256 图放大或伪拼接。不同上下文不宜作架构本身优劣的因果比较。

AnyChange 采用离线数组后端 grid32/角度155/batch8。**当前 MCP 网格上限仍为16**，
并要求带真实地理信息和 QA 的 GeoTIFF。此次 PNG 离线评估没有编造坐标，
没有扩展 MCP 契约，也不等于旧 grid8/角度145 部署策略的成绩。

## 6. 登记库与不能更改的证据用途

`scripts/build_dataset_model_registry.py` 生成 `configs/registry/` 中的 datasets、models、
relationships、evaluations、manifest JSON。架构、具体权重、数据集、评价协议分别登记，
DDPM 的权重身份同时包含扩散模型和检测头。52 条数据资源不等于都已经下载或完整测完。

最新 24 条原域/复验与 34 条迁移筛查结果已通过验收后导入。
迁移记录标为 `transfer_screening`，全部 `eligible_for_routing=false`。
原数据域核对、测试成绩、旧外部复验均不能直接当开发选模参考。
生产默认参考仍为 `configs/agent/domain-routing-evidence.json` 的原有 4 条参考、2 条测试。
不要根据这轮测试排名直接改默认模型、阈值或声称 Agent 获得了增益。

## 7. 建议接手顺序

1. 阅读本文与 `docs/building-domain-models.md`、`docs/domain-review.md`、`docs/registry.md`。
2. 检查当前分支、未提交文件和已有实验产物，确认已完成结果，不重复跑整批昂贵模型。
3. 如继续寻找泛化更好的模型，先核实任务/标签一致、官方具体权重、训练来源、
   原始输入与测试协议；优先有跨域证据或多域训练来源清楚的候选，不凭论文标题下结论。
4. 在新预测前冻结数据、协议、权重、预算和判定指标；先核对原域实现，再测外部数据。
   原域健康只排除部分接入问题，不能把全部跨域下降自动归因于模型架构。
5. Agent 调度改进要使用单独开发参考；用未参与调优的新验收数据比较强固定基线、
   规则与 LLM。比较 F1/IoU、覆盖率、误转人工、调用次数与成本，保留失败记录。

目前没有用户指定的新候选模型或明确后续改动。接手后先汇报理解与建议，不自行宣称
需要从头训练全部模型、重建框架或制作网页。

## 8. 可重复检查的命令

在项目根目录 CMD 中逐条执行，每条命令为单行。

```bat
agent_runtime\.venv\Scripts\python.exe scripts\build_dataset_model_registry.py --check
mcp_services\domain_review\.venv\Scripts\python.exe scripts\validate_building_generalization.py
```

按需恢复尚未完成的评估时，评估程序会校验并复用已有同身份结果；当前这两批均已完成，
接手无需重新启动整批推理。MCP 全库发现可用下列命令，不需 Key，但不代表精度验证：

```bat
agent_runtime\.venv\Scripts\python.exe scripts\run_mcp_agent.py --list-tools
```

最新筛查脚本为 `scripts/evaluate_building_generalization.py`、
`scripts/validate_building_generalization.py`、`scripts/plot_building_generalization.py`。
绘图脚本可使用原 Conda 环境；不要假定 Agent 环境有 Matplotlib/NumPy。

## 9. 转移给另一个 AI/电脑需要的材料

同一台电脑：让 AI 打开本项目根目录，先读本文并核对 Git 状态。异机 clone 需要检出
`codex/lagent-mcp-agent` 工作分支，并按需要补充未纳入 Git 的本地数据与权重。

异机/网页 AI：提供当前代码快照（至少 algorithms、mcp_services、agent_framework、scripts、
configs、tests、docs、evaluation、frontend、Multi_change 与所需 lagent-main），并附两批最新实验的
study/summary/validation、迁移结果图及登记库。若只讨论方案，这些结果文件足够；
若要复算逐图分数，还需 rows、对应 Mask、输入影像、标签和来源清单。

实际运行模型还需权重。权重在 `RS-Weight/` 及部分 `algorithms/*/checkpoints/`、
`Multi_change/models_ckpt/`，通常不在 Git 中。准确位置/哈希查 `configs/registry/models.json`
及各模型的 checkpoint/WEIGHTS 说明；部分权重需静态转换，不能仅改文件名。
大型数据在 `RS-Dataset/`，部分历史 LEVIR-MCI 在 `work/` 和项目外数据归档；不要假设
clone 仓库会自动得到它们。`.venv` 不作为通用移植包，按服务的 pyproject/uv.lock 重建。

不导出 API Key、凭据库、无关个人文件或未经检查的本机配置。不要把完整 outputs、work、
数据和全部环境盲目压进一个包；先按“讨论代码 / 复算指标 / 重跑模型”确定传输范围。
