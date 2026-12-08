# 数据集、模型权重与评估关联库

维护入口为 `scripts/build_dataset_model_registry.py`，生成文件位于 `configs/registry`。Agent 的 `rs_search_dataset` 和 `rs_search_model` 会读取这套登记库。

## 文件和身份

- `datasets.json` 登记数据资源，使用稳定的 `dataset_id`。记录任务、模态、标签、数据划分、来源及已评估版本。每份评分用的样本清单单独保留路径和 SHA256，镜像、抽样和完整官方划分在协议中说明。
- `models.json` 保留原调研记录 ID。实际部署的条目补充 MCP 工具、输入输出 Schema、运行环境、状态和准确权重。`checkpoint_id` 由模型记录 ID 与权重 SHA256 产生。DDPM-CD 的身份同时包含扩散模型与检测头。无学习权重的方法以模型或方法记录 ID 关联，`checkpoint_id` 为空。
- `relationships.json` 关联训练来源、调研候选、验证参考和测试记录。纯公式或离线数组诊断仍在对应评估的 `evaluation_kind`、`protocol` 中明确标记。
- `evaluations.json` 保存每次评价的指标、样本范围、协议、计算成本和限制，并链接原始报告及其 SHA256。数值从现有报告导入。
- `manifest.json` 保存本版统计和上述四个文件的 SHA256。文件损坏或被单独改写时，Agent 查询会报错并提示重建。

模型架构、权重和适用场景分别记录。同一模型的不同权重保持各自 ID。同一权重在原调研表中的多条任务描述通过 `canonical_model_id` 指向部署实例，例如 R046 指向 BiFA-CLCD 的 R024。调研候选保留 `survey_only` 状态，两个当前阻塞候选保留错误原因。

## 数据与验证范围

本版保留 47 条原数据资源，新增 RB-SCD、NAFD、GBMT-SLID、HKSCD、Burn Intensity 共 5 条，共计 52 条。保留 92 条调研模型或方法记录，新增 SAR 一般变化与独立 IR-MAD 方法记录，共计 94 条。

35 个规范部署条目中，22 个为可运行的模型权重配置，11 个为无学习权重的方法，2 个阻塞。共有 23 组数据源的 131 条模型评价记录，关联记录共 272 条。其中包含建筑七候选的 28 条开发参考及验收记录、原数据域协议核对及同实现外部复验的 24 条记录，以及九配置四域迁移筛查的 34 条记录。新增加实际评分的数据源是 LEVIR-CD；MCI 的 LEVIR-MCI 测试与其单列。统计包含正式测试、抽样、事件子集和算法核心诊断，各项证据的语义与协议随条目保留。

生成时核对模型本地文件指纹及报告中记录的推理权重。数据元信息缺少可靠依据时写入 `null`，并列入 `unknown_fields`。`checked_date` 表示本地文件和历史材料的本轮检查日期，外部来源的访问与核验范围以原调查记录和对应报告为准。许可仍有待澄清的条目。

## 维护和检查

在项目根目录的 CMD 中逐条执行。

```bat
agent_runtime\.venv\Scripts\python.exe scripts\build_dataset_model_registry.py
agent_runtime\.venv\Scripts\python.exe scripts\build_dataset_model_registry.py --check
```

构建只读取已有材料，校验权重哈希，无需加载神经网络。若新增评分报告属于未映射的数据集或模型，会停止并指出需要补充的映射。早期重试结果通过脚本中的 `SUPERSEDED` 列表明确排除，原文件继续保留。

已安装的权重和原始评估报告是本地核验的依赖。跨机器复制登记库可以查询来源和既有指标，执行模型和运行完整 `--check` 还需准备相应文件。

## Agent 使用

`rs_search_model` 支持模型名称、模型 ID、checkpoint ID 或 MCP 工具名称检索，并支持 `task_id` 过滤。结果返回可用状态、输入要求和每条评估的证据范围。`rs_search_dataset` 支持数据集名称、ID 与任务过滤。

新增的测试集和诊断成绩标为 `eligible_for_routing=false`。既有冻结路由参考保留用途，建筑调度继续从原有 `configs/agent/domain-routing-evidence.json` 读取参考记录。独立测试成绩供查询与结果分析使用，后续确定新参考集时再发布相应路由证据。

2026-12-08 的原域核对只有在全量汇总和逐像素验收通过后才导入，导入时再次检查每配置汇总及逐图记录的指纹。原域结果标为 `original_domain_test`，已看过的外部裁片复验标为 `external_revalidation`；二者均不可自动进入路由。MCI、C16 和 DDPM-CD 在该日对齐连续 NCHW 输入，历史记录保留原版本并标注需复核，不能混作当前版本证据。

后续四域迁移筛查标为 `transfer_screening`，仍不具备路由参考资格。外部数据域按每个检查点的任务训练来源单独判断，MCI 的 LEVIR 分数不计作独立外部域；AnyChange 的并集分数标明类无关候选用途及离线 grid32 配置，不能冒充现有 MCP grid<=16 策略的部署精度。该轮 2,176 份裁片预测已复算，登记库完整性检查通过。 [迁移筛查与核验](../reports/building-generalization-20261208/frozen-v1/validation.json)

## 本机验收

登记库完整性检查通过。4 项新增回归检查覆盖双权重身份、测试集用途限制、文件篡改拒绝和关联完整性，4 项既有建筑路由检查也通过。

通过真实 MCP 子进程完成 4 次查询，分别核对 GBMT-SLID 数据集、BiFA-CLCD 的权重及 F1、Landslide4Sense 的阻塞状态、AnyChange 的单点查询诊断记录。 [查询验收记录](../outputs/mcp-registry-validation/4791c0ed/summary.json)

## 登记库驱动的候选筛选

新增 MCP 工具 `rs_select_change_tools`，使用 `configs/registry/selection-contracts.json` 中的前置契约。输入为 T01–T18 任务 ID、当前发现的工具名称，以及双期 RGB 路径、既有画像或专用分析清单三者之一。可补充调用方声明的数据集 ID。

工具检查任务范围、操作类型、当前工具列表、阻塞状态和权重指纹。RGB 使用实际影像画像核对格式和原生尺寸。专用清单检查结构标识、必要字段、文件存在性、日期和部分栅格头信息、选择波段与网格。S-CCD 更新需既有状态，AnyChange 单点查询需带时间身份的像素点。

返回每个候选的 `precheck_passed`、`needs_input`、`incompatible`、`unavailable` 或 `blocked` 状态，附排除原因、缺项、后续检查与评估报告出处。`precheck_passed` 表示前置契约通过，具体模型仍执行自己的完整校验。辐射定标、质量掩膜与物理配准正确性仍需对应检查。候选按记录顺序列出，登记库测试成绩供说明适用范围，自动推荐仍需相应任务的冻结参考和选择策略。

既有建筑复核入口在发现新工具时，自动先筛候选，再将通过筛选的工具交给建筑证据路由。已有工具目录缺少新接口时继续支持原调用链。

可用下面的命令验证筛选与真实建筑流程。无需 API Key。多数契约样例为合成数据，T04 用合成尺寸元数据检查选择逻辑。真实建筑流程使用本机 LEVIR-MCI 的 `test_000237.png`。

```bat
mcp_services\domain_review\.venv\Scripts\python.exe scripts\validate_tool_selection.py --mcp
```

也可以继续从现有入口运行单对建筑复核。

```bat
agent_runtime\.venv\Scripts\python.exe scripts\run_mcp_agent.py --review-building --dataset-id levir-mci --image-before work\cdd-building-eval-20261118\test\A\test_000237.png --image-after work\cdd-building-eval-20261118\test\B\test_000237.png
```

候选筛选的 23 项契约用例和真实 MCP 建筑链路均通过。本轮另通过 9 项筛选回归及 8 项登记库、建筑路由回归。真实流程使用筛选后的候选集合，由既有参考证据选择 TinyCD，完成推理和掩膜检查，状态为 `candidate_ready`。 [筛选与执行验收](../reports/tool-selection-20261207/0a25af66/summary.json) [建筑流程记录](../reports/tool-selection-20261207/0a25af66/building_review.json)

建筑七候选比较使用的开发参考登记为 `development_reference`，验收成绩登记为 `development_held_out`，两者的默认路由资格均为 false。实验选择通过现有建筑入口的 `--routing-evidence` 显式传入。新的 MCI 二值建筑接口和实验参考的实际 MCP 验收通过，原默认 ValaisCD 停止分支也通过。 [真实 MCP 验收](../outputs/building-seven-validation/cb890c10/summary.json)
