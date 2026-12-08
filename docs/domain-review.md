# 多数据集调研清单第 5–10 阶段实施记录

现行可查询登记库位于 `configs/registry`，已关联后续真实数据评估及 MCP 工具状态。文件结构、更新命令与核验范围见 [登记库说明](registry.md)。下文保留各阶段的实验协议和结果。

以 T01 建筑变化开展跨域评估，对 T05 森林变化补做发布测试集复跑。两个版本的 TinyCD 使用各自原有权重和预处理。评估脚本复用 MCP 的模型后端，并以原尺寸计算像素指标。

## 第 5、6 阶段　评估和登记库

使用从原发布归档校验过的 LEVIR-MCI 官方测试影像。从测试列表按固定哈希排序选出 24 对路由参考和 48 对评估影像，样本 ID 分开。建筑像素为正类，道路和背景为负类。记录每份输入、模型权重的 SHA256，保存加载时间、推理时间、CUDA 峰值、逐图混淆计数、预测和 TP/FP/FN 预览。该切片划分无法确认原始场景、地理区域或权重训练数据的独立性。

登记库复用第二阶段原始调研，现有 47 个数据资源、92 条算法权重组合和 141 条关联记录。建筑工具绑定准确的服务、工具、原生尺寸和权重指纹。数据域参考分数与地理留出测试分数分开记录，路由只读取参考分数。森林变化复跑使用 33 对发布方测试影像，使用发布准备过程得到的 256×256 输入和标签，F1 为 0.539，IoU 为 0.369。其训练集与测试集间的地理独立性仍待确认。 [登记库](../reports/cross-domain-review/90edec8187/registry/) [T05 复跑记录](../reports/cross-domain-review/forest/df01bafc9d/summary.json)

原 MCI 分割分支另外在 LEVIR-MCI 官方 1,929 对测试图上完成复跑。沿用原像素映射 `0=背景，128=道路，255=建筑`，汇总三类混淆矩阵。mIoU 为 **86.55%**，论文表 II 报告为 **86.43%**，相差 +0.12 个百分点。道路 IoU 为 79.54%，建筑 IoU 为 82.00%，宏 F1 为 92.58%。本次仅调用原 MCI 检测 logits，未计算 Caption 指标。 [本地完整测试](../reports/cross-domain-review/mci-semantic/95ae9a3897/summary.json) [原论文表 II](https://arxiv.org/html/2403.19646v3)

## 第 7、8 阶段　输入画像、匹配和路由

画像读取 RGB 及地理栅格的尺寸、类型、波段、已有 CRS 和有效性信息。RGB 特征包括亮度、对比度、熵、纹理。RGB256 可执行全局平移检查，地理栅格可比较网格元数据。缺失的传感器、日期和云量保持未知。多个代表样本组成数据域画像，匹配工具在兼容的任务和输入尺寸内返回 Top-K 统计距离与缺失字段。

路由先检查数据格式、任务、原生尺寸、错位证据、工具及权重可用性。然后在调用方提供的数据集标识上查询同协议、同权重的实测参考，分别记录样本量、F1 和推理成本。没有本地证据时默认返回人工复核。启用试用选项后，可以记录有条件试用的兼容候选。当前已有 LEVIR-MCI、ValaisCD 和 Forest-Change 统计画像，匹配分数随结果返回，数据集身份仍由调用方提供。

结果检查保存掩膜网格、像素分布和有效区信息。已确认错位、无可用候选或无法可靠判断时可返回人工复核。主模型失败或输出退化时，允许比较一次同条件备选。比较结果生成分歧掩膜，保留主候选和备选各自的文件。结果记录中包含实际检查到的配准状态，其中 `unknown` 表示平移证据不足。

## 第 9、10 阶段　接入、实验和归档

一个 `domain_review` 服务新增 8 个 MCP 工具，覆盖画像、数据集和模型检索、匹配、证据路由、结果检查、比较与标签评分。托管工作流以程序控制顺序和预算。原 Lagent/ReAct 也可直接调用这些工具。真实 DeepSeek 一次完成了影像画像、路由、TinyCD 推理与结果检查。

48 对标注样本上的固定 TinyCD 接受 48 对，F1 为 0.893，调用 48 次。固定两个模型做掩膜并集接受 48 对，F1 为 0.881，调用 96 次。动态流程接受 19 对并调用 73 次。共有的 19 对上，动态与固定 TinyCD 的 F1 均为 0.902，IoU 均为 0.821。试点证明候选选择、掩膜复核和停止链路可执行。本轮实验尚未观察到动态流程较固定单模型的精度或成本优势。

人为给 12 对样本的 T2 施加向右、向下各 4 像素偏移。平移检查确认 1 对并在检测前停止，其余 11 对为未知。这个结果说明当前配准诊断的覆盖仍有限。48 对评估样本中，提供数据集标识并检查输入后，46 对进入模型选择。只提供影像统计而缺少数据集标识时，48 对均未自动选模型。

已归档的文件：

- 能力与输入输出契约见 [MCP 服务说明](mcp-services.md)，本轮候选和开放问题见 [第二至四批接入记录](multidomain-integration.md)。
- 数据集、模型、权重来源和许可证据见 [调研记录](../reports/dataset-model-research-20261205/research.json)。
- 指标、覆盖率、模型调用、分组和耗时见 [实验汇总](../reports/domain-review-20261205/ee87c46f56/summary.json) 和 [逐图评分](../reports/domain-review-20261205/ee87c46f56/per_sample.csv)。
- 真实 MCP 与 DeepSeek 调用见 [链路验收](../reports/domain-review-20261205/ee87c46f56/mcp-verification/4607ee41/summary.json)。
- 退化输出触发一次备选并保存分歧掩膜，见 [备选复核记录](../reports/domain-review-20261205/ee87c46f56/mcp-verification/975848bb/secondary_review.json)。

## 复跑

在项目根目录运行。首次部署安装服务环境：

```bat
powershell -File scripts/setup_mcp_services.ps1 -Service domain_review
```

有已校验的 LEVIR-MCI 测试数据时，可按现有 `evaluation.prepare` 生成样本清单。用带 Torch、OpenCV 和 Rasterio 的现有 AnyChange 环境复跑：

```bat
mcp_services\anychange\.venv\Scripts\python.exe scripts\evaluate_domain_review.py --device cuda --publish-local-evidence
```

`--publish-local-evidence` 将此试验的参考样本摘要和权重证据写入本机配置。省略它时，评估输出只写进独立报告目录。部署时按数据域保留合适的参考证据，新增对照样本应有独立的地理、场景或事件划分。

对一对已有配准证据的影像运行托管工作流。路径示例取自本机 LEVIR-MCI 原测试集：

```bat
agent_runtime\.venv\Scripts\python.exe scripts\run_mcp_agent.py --review-building --dataset-id levir-mci --image-before work\cdd-building-eval-20261118\test\A\test_000237.png --image-after work\cdd-building-eval-20261118\test\B\test_000237.png
```

该入口无需 API Key。候选通过掩膜检查时返回 0，交人工复核时返回 2。运行目录留有 `building_review.json`、`invocations.json` 和已验证的输出文件。

## ValaisCD 跨域验收

数据来自 EPFL 的 ValaisCD 固定发布版本 `dbf58176968d17c964cfda960a314b243f73ca8b`，是 2017 与 2023 年 0.5 米航空正射影像，建筑变化标签来自制图建筑轮廓。用 Sierre 验证区 24 对建立路由参考，Martigny 测试区 128 对用于性能评价，两地无交叉。固定哈希取样不读取标签内容，测试中有 13 对含正类。使用发布方未筛选归档，与论文筛选子集的协议有别。两个整包 SHA256 均与固定版本的发布清单一致，参与评分的样本与整包校验后提取的文件逐一核对，SHA256 完全一致。 [ValaisCD 发布库](https://huggingface.co/datasets/EPFL-ECEO/ValaisCD) [样本及指纹](../reports/cross-domain-review/90edec8187/study-index.json) [整包与评分样本复核](../reports/cross-domain-review/90edec8187/archive-verification.json)

ValaisCD 测试切片中，TinyCD-LEVIR 的 F1 为 0.119、IoU 为 0.063，TinyCD-WHU 的 F1 为 0.049、IoU 为 0.025，固定双模型并集的 F1 为 0.119、IoU 为 0.063。并集提升召回，同时增加误检。按参考 F1 排名即出候选的原动态策略打了 221 次模型调用，只接受 19 对。在这同一组 19 对上，动态策略 F1 为 0.076，固定 LEVIR 为 0.193。路由参考区的排名与测试区排名相反，说明单一参考区的有限样本可导致模型排序失效。逐图记录包括掩膜和误检漏检像素，分组报告按无标注变化、变化占比至多 1% 和大于 1% 分类。 [原策略对照](../reports/cross-domain-review/dae0fad6c5/summary.json) [分组错误分析](../reports/cross-domain-review/90edec8187/error-analysis.json)

建筑路由增加可复查的试点门槛，参考集 F1 至少 0.50。该值是当前工程规则，尚未根据独立业务样本标定。两份 TinyCD 权重在 ValaisCD 参考区的 F1 分别为 0.039 和 0.149，因此加门槛后的策略将 128 对全部转人工，检测调用为 0。影像画像和证据查询仍有成本，人工成本暂未纳入，也没有可以和固定流程计算 F1 的共同接受样本。原 Lagent 使用本机保存的 DeepSeek 凭据，真实完成画像和证据路由，停止检测分支。 [更新后对照](../reports/cross-domain-review/90edec8187/summary.json) [托管入口记录](../outputs/mcp-agent/20261205-203953-b6e06c3c/building_review.json) [真实 Lagent 调用轨迹](../outputs/mcp-agent/20261205-203529-5f1fe6be/invocations.json)

同一版本重跑 LEVIR-MCI 的 MCP 回归，8 个复核工具均被调用。正常样本完成 TinyCD 检测，退化样本只调用一次备选并保存分歧掩膜，域未知和无可用模型均在推理前停止。 [MCP 回归记录](../reports/domain-review-20261205/ee87c46f56/mcp-verification/42eec097/summary.json)

数据域匹配回测隐藏了域名称和地理位置。32 对留出的 RGB256 影像中，只有兼容性元数据时全部保留未知。统计特征正确 15 对，固定 SAM ViT-B 视觉特征正确 24 对，等权融合正确 14 对且有 11 对弃权。这个小样本结果保留为消融。SAM 是通用视觉编码器，分数仅用于探查数据域，当前生产路由仍依赖明确的数据集身份和实测成绩。 [匹配消融](../reports/cross-domain-review/90edec8187/matcher-ablation.json)

配准诊断新增互选 SIFT 特征的全局平移证据。合成平移纹理用例验证了坐标方向及低纹理退出。对 48 对真实 LEVIR-MCI 样本，将 T2 向右和向下各平移 4 像素。新旧方法各检出 2 对，原始组也各标记 2 对。原始组缺独立配准真值，新方法在该扰动回测中未观察到增益。 [配准消融](../reports/cross-domain-review/90edec8187/alignment-ablation.json)

## 跨域复跑及剩余验收

用现有 AnyChange 推理环境复跑。首条命令访问固定版本网络字节范围，支持传入 `--proxy`。第二条命令不传 `--publish-local-evidence` 时只产生报告：

```bat
mcp_services\anychange\.venv\Scripts\python.exe scripts\prepare_valais_review.py --range-only
mcp_services\anychange\.venv\Scripts\python.exe scripts\evaluate_cross_domain_review.py RS-Dataset\ValaisCD\pair-index.json --publish-local-evidence
mcp_services\mci_road\.venv\Scripts\python.exe scripts\evaluate_mci_semantic.py
```

已下载两个完整 ValaisCD ZIP 时，可以省略 `--range-only`，通过本地整包哈希核对后提取。第三条命令使用原 MCI 推理环境和已冻结的 LEVIR-MCI 准备清单。

二值与多类栅格评分走现有 MCP。时序和三维增加独立评分入口 `scripts/score_structured_changes.py`，会记录预测和真值 SHA256。时序用站点和日期在指定容差内一对一匹配，报告事件 F1 和平均日期误差。点云使用同一坐标框架下已对应到参考点的 ID，报告有效覆盖率、变化 F1 和米制位移误差。两种工具已用可直接求出答案的小样例检查。时序输入为含 `site_id`、`date` 的 JSON 数组，点云输入含 `frame_id`、`units` 和 `points`，点记录含 `point_id`、`valid`、`changed`、`signed_distance_m`。事件评分需通过 `--tolerance-days` 指定容差。

自动模型路由的 A/B/C 对照目前覆盖建筑变化。现有实验提供了自动停止的证据，精度、成本和扰动恢复方面的收益尚未证实。

## 真实标注补测

本轮冻结数据发布版本、测试子集及模型权重。样本按 ID 规则选取，取样不读取标签。二值 F1 和 IoU 以测试像素累计的 TP、FP、FN 计算。尺寸不同时使用模型原生窗口并按原坐标拼接，保留原标签网格。逐样本文件记录混淆计数和预测，报告保留输入清单及其指纹。先前的 LEVIR-MCI、ValaisCD 和 Forest-Change 评估继续作为各自数据域的参照。

- **T01 建筑变化。** WHU-CD256 公开分包的 744 对测试影像上，TinyCD-WHU 的 F1 为 0.917，TinyCD-LEVIR 为 0.666。S2Looking 作者测试集固定取 48/1,000 对，原生 1024 窗口的 ChangerEx-R18 得到 0.607，TinyCD-LEVIR 以原生 256 窗口拼接得到 0.045。WHU 分包只核对到图块 ID 层面的划分，未核实与训练权重对应的地理重叠。Changer 的公开模型配置使用了该数据域的测试集进行模型选择。 [WHU 原始发布](https://gpcv.whu.edu.cn/data/building_dataset.html) [WHU 权重报告](../reports/labelled-task-coverage/whu-tinycd_whu-b6edc234/summary.json) [LEVIR 权重报告](../reports/labelled-task-coverage/whu-tinycd-7feb36e0/summary.json) [S2Looking 发布](https://github.com/S2Looking/Dataset) [Changer 报告](../reports/labelled-task-coverage/s2looking-changer-27f0fbc3/summary.json) [TinyCD 报告](../reports/labelled-task-coverage/s2looking-tinycd-41447a8a/summary.json)
- **T02 道路变化。** 此前在 LEVIR-MCI 的 1,929 对测试数据上，MCI 道路 F1 为 0.886，IoU 为 0.795。CRCD 和 WRCD 有作者人工道路变化标注，原包由百度网盘分发，本轮未取得可评分的原始影像和标注。 [MCI 测试结果](../reports/cross-domain-review/mci-semantic/95ae9a3897/summary.json) [CRCD 与 WRCD 发布](https://github.com/fightingMinty/Road-Change-Detection-Dataset)
- **T03 混合地物二值变化。** DSIFN-CD 发布的西安测试划分共 48 对，ChangeFormer-DSIFN、BiFA-DSIFN 和 BiFA-SYSU 的 F1 分别为 0.864、0.713、0.186。SYSU-CD 第一测试分片有 1,334 对，从中固定取 192 对，BiFA-SYSU、ChangeFormer-DSIFN、SNUNet-CDD 的 F1 分别为 0.833、0.396、0.225。DSIFN 上窗口上下文有 256 和 512 两种，分数同时受模型、训练域和窗口上下文影响。SYSU 样本的代表性限于已测分片。 [DSIFN-CD 测试发布](https://huggingface.co/datasets/EVER-Z/torchange_dsifn-cd) [DSIFN 主结果](../reports/labelled-task-coverage/dsifn-changeformer_dsifn-0824df2c/summary.json) [SYSU-CD 发布](https://github.com/liumency/SYSU-CD) [SYSU 主结果](../reports/labelled-task-coverage/sysu-bifa_sysu-79c3d660/summary.json)
- **T04 土地覆盖语义变化。** 从 ChangeMamba 作者在 SECOND 发布包的 `test.txt` 中固定取 32/1,694 对。MambaSCD-Tiny 在原生 512 网格的二值 F1 为 0.733，IoU 为 0.579。按两期分别累计 7 类混淆矩阵，变化前、后的 mIoU 分别为 0.381 和 0.421，均含背景或未赋类。测试名单与训练名单无重复 ID。这是便携推理实现的抽样指标，官方 SeK、完整测试集和新数据域仍待验证。 [ChangeMamba 作者代码](https://github.com/ChenHongruixuan/ChangeMamba) [SECOND 发布](https://zenodo.org/records/15479555) [语义变化实测](../reports/labelled-task-coverage/second-mambascd-64a7b2c6/summary.json)
- **T05 森林变化。** 在此前 Forest-Change 场景评估之外，用 JL1-CD-Trees 的 83 对测试影像复查了 Forest-Chat，F1 为 0.344。JL1 是树木场景子集，掩膜标注通用变化，分数不能用于衡量森林变化类别的精度。已核对 Atlantic Forest 可下载发行内容为单时相影像，双时相森林独立真值仍需补充。 [JL1 测试发布](https://huggingface.co/datasets/JimmyBrocko/JL1-CD-Trees) [逐图诊断汇总](../reports/labelled-task-coverage/jl1trees-forest_chat-e89ccc34/summary.json)
- **T09 火烧。** Prithvi 运行了官方 HLS Burn Scars 模型测试名单中的固定 24/120 个切片，火烧像素 F1 为 0.955，IoU 为 0.913。样本 ID 与训练、验证名单无交叉，8 个测试瓦片编号也出现在训练名单。该试验衡量单时相火烧迹地分割，双时相 dNBR 和新发火烧范围仍待独立评估。 [官方模型与拆分](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars) [火烧实测](../reports/labelled-task-coverage/hls-prithvi-f9837d64/summary.json)
- **T11 建筑毁损。** xView2 第一测试分片固定取 48 对，覆盖 8 个灾害事件。ChangeOS-r18 建筑定位像素 F1 为 0.853。完好、轻损、重损和摧毁的像素 F1 分别为 0.665、0.408、0.668、0.692。协议采用逐像素统计，官方竞赛级指标和第二数据域尚待复测。 [ChangeOS 作者代码](https://github.com/Z-Zheng/ChangeOS) [xView2 测试分包](https://huggingface.co/datasets/EVER-Z/torchange_xView2) [毁损实测](../reports/labelled-task-coverage/xview2-changeos-b137731e/summary.json)
- **T18 通用变化候选。** AnyChange 自动模式在 WHU-CD 和 SYSU-CD 各取 24 对原生 256 影像，同一实验参数下并集掩膜的 F1 分别为 0.335 和 0.254。把标签中至少 16 像素的八连通区域作为参考，有单个候选达到 IoU 0.50 的比例分别为 5/24 和 6/44。该协议评估类无关候选，参考连通域不提供实例身份，单点查询未纳入本批评分。 [AnyChange 作者代码](https://github.com/Z-Zheng/pytorch-change-models) [WHU 候选报告](../reports/labelled-task-coverage/whu-anychange-2ea3021a/summary.json) [SYSU 候选报告](../reports/labelled-task-coverage/sysu-anychange-a8020062/summary.json)

复跑入口为 `scripts/prepare_labelled_change_pairs.py`、`scripts/evaluate_labelled_change_pairs.py`、`scripts/evaluate_second_coverage.py`、`scripts/evaluate_xview2_coverage.py`、`scripts/evaluate_hls_burn_coverage.py` 和 `scripts/evaluate_anychange_coverage.py`。按模型使用独立推理环境，避免上游同名模块冲突。数据包和本地切片保存在 `RS-Dataset`。新结果只用于评估，尚未用于修改 Agent 路由阈值或默认候选。

## 后续场景验收

- **T02 道路。** MCI 道路头在 RB-SCD 的 25 对公开预览图上 F1 为 0.648、IoU 为 0.479。通过相同文件名配对，排除影像 ID 4723 和仅有标签的 ID 4732。将道路和桥梁转换颜色统一视为正类，预览集不具备官方测试划分。CRCD、WRCD 的原始二值道路标注对照仍开放。 [RB-SCD 预览](https://github.com/AeroVILab-AHU/RB-SCD/tree/main/dataset_samples) [MCI 域外诊断](../reports/labelled-task-coverage/rbscd-mci-9f4d79b1/summary.json)
- **T07、T16 时序。** 使用 pyxccd 作者发布的 NAFD Landsat 观测和人工解译的扰动年份区间。固定取 128 个站点，123 个达到两个算法共同输入条件。以 1991 至 2012 年为评分区间，S-CCD 按年回放更新的事件 F1 为 0.613，COLD 回顾检测为 0.560。共有 36 个参考事件，分别匹配 23 个和 21 个。参考标签是年份区间，未据此计算日级报警延迟。此证据用于森林扰动等通用光谱变化，农田专项仍需事件标注。 [作者评估数据和协议](https://github.com/Remote-Sensing-of-Land-Resource-Lab/pyxccd/blob/80881ce265ef4f2cff7c58217223ea6ca2caac04/tutorials/notebooks/10_performance_eval_general_landsat.ipynb) [时序实测](../reports/labelled-task-coverage/nafd-cold-sccd-6da06998/summary.json)
- **T08、T12 洪水及同模态 SAR。** 在 Kuro Siwo GRD 四个测试分片的固定前缀中，69 个完整样本来自 4 个洪水事件。相同有效像素上，三时相 FloodViT 的洪水 F1 为 0.761，两时相 VV 后向散射变化基线为 0.299。发布数据中超出已说明类别的编码 3 仅在评分时排除。SAR 基线的信息范围更广，本实验只核对洪水标注，不能衡量一般地物变化性能。WorldFloods 光学双时相仍待验收。 [Kuro Siwo 发布](https://huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-Webdataset) [洪水对照](../reports/labelled-task-coverage/kuro-siwo-grd-fc20072a/summary.json)
- **T09 双时相火烧。** 从 NASA/IBM Burn Intensity 的 296 对有共同 ID 和标签的切片中固定取 24 对，覆盖 24 个事件名前缀。使用一致网格上的火前、火后 NIR 和 SWIR2，按项目默认 dNBR 0.20 阈值检测，与低烈度及以上标签对照，F1 为 0.00057。2–4 类的 dNBR 中位数均为负，说明这组数据需要核查波段和采集期口径后再考虑阈值校准。排除编码 0 后结果接近。数据包提供 TOA 光谱样值及阶段分包，未给出逐图可核实的采集日期，故此为核心公式诊断。 [NASA/IBM 数据包](https://huggingface.co/datasets/ibm-nasa-geospatial/burn_intensity) [dNBR 实测](../reports/labelled-task-coverage/burn-intensity-dnbr-6e224c08/summary.json)
- **T13 异构变化。** 原生 MATLAB IRG-McS 在作者 Italy 光学图像对上 F1 为 0.791，在 UiT California 的 Landsat 8 与 Sentinel-1A 配对上为 0.483。California 按四像素步长取样后分两块评分，参考来自另一对 SAR 的人工阈值标注。两个试验使用服务政策允许的 2,000 个超像素，具体图像输入和切块协议与论文有差异。 [Italy 作者数据](https://github.com/yulisun/IRG-McS/tree/main/datasets) [California 作者数据](https://sites.google.com/view/luppino/data) [Italy 结果](../reports/labelled-task-coverage/italy-irg-mcs-4fa17148/summary.json) [California 结果](../reports/labelled-task-coverage/california-irg-mcs-1fc8cd38/summary.json)
- **T14 城市多光谱。** FC-Siam-diff 在 OSCD 全部 10 个官方测试城市上 F1 为 0.410、IoU 为 0.258。使用作者配准后的 13 波段、逐期整景归一化和原生 96 像素窗口。城市 F1 为 0.061 至 0.713。权重发布者没有公开具体训练城市名单，跨城市独立性仍需核验。 [OSCD 官方数据](https://rcdaudt.github.io/oscd/) [多光谱实测](../reports/labelled-task-coverage/oscd-fc-siam-diff-5fca9586/summary.json)
- **T15 高光谱。** 在 Bay Area 的 224 波段 AVIRIS 双时相图像上，原始光谱样值的 CVA 与 Otsu 得到 F1 0.474。标签沿用 MathWorks 示例的 `groundTruth > 0` 约定。该数据示例包缺少 T15 服务要求的物理反射率、波段宽度与地理信息，分数仅用于算法核心诊断。 [Bay Area 原始数据说明](https://gitlab.citius.gal/HPC4RS/ChangeDetectionDataset/-/tree/master/bayArea) [MathWorks 示例](https://www.mathworks.com/help/images/change-detection-in-hyperspectral-images.html) [CVA 结果](../reports/labelled-task-coverage/bayarea-cva-ff6a25c0/summary.json)
- **T17 点云。** 原生 CloudCompare M3C2 在 HKSCD 的双期测试块中固定取 12 个局部区域，271,091 个参考点获得可评分结果，有效覆盖率 93.0%，变化 F1 0.178。参数使用工程试验值 0.05 米配准误差，点标签衡量几何变化与数据集二值标注的吻合程度。数据未提供独立实测的逐点位移，因此不计算真实位移 MAE。 [HKSCD 作者发布](https://doi.org/10.6084/m9.figshare.31745005) [点云实测](../reports/labelled-task-coverage/hkscd-m3c2-8c9b5dc5/summary.json)
- **T18 单点查询。** 在与自动模式对应的 WHU-CD 和 SYSU-CD 每 24 对图像上，以标签中的变化区中心邻近点作为正提示。单候选 IoU 达到 0.50 的正提示分别是 1/7 和 1/24。两组各另测 24 个背景提示。无可用查询提议分别出现 21 次和 38 次，包含正、负两类试验。这个协议用于检查已给定查询点的处理能力。 [WHU 单点结果](../reports/labelled-task-coverage/whu-anychange-point-1daf9a56/summary.json) [SYSU 单点结果](../reports/labelled-task-coverage/sysu-anychange-point-2429976d/summary.json)

## 耕地和新发滑坡验收

- **T06 耕地变化。** BiFA 的 CLCD 权重在镜像测试划分的全部 120 对影像上取得 F1 0.789、IoU 0.651、精确率 0.839、召回率 0.745。以固定象限顺序将每期四幅 256 像素裁片及掩膜拼回 512 像素网格，拼接无需插值。120 对影像的接缝检查同意该顺序，跨划分的缩略图检查没有发现近乎相同的影像对。影像来自镜像 JPEG，原包的像素、划分及与权重训练样本的地理重叠尚未独立核验。 [CLCD 作者发布](https://github.com/liumency/CropLand-CD) [镜像固定版本](https://huggingface.co/datasets/ericyu/CLCD_Cropped_256/tree/be19071d5be3919f995dd903c7ff90ec6872c9d8) [BiFA 实测](../reports/labelled-task-coverage/clcd-bifa_clcd-4a402513/summary.json)

将镜像三个 Parquet 分片放到 `RS-Dataset/CLCD` 后，可按下面两条命令复跑耕地试验。数据准备借用本机已装 `pyarrow` 的独立环境，推理使用 BiFA 环境。

```bat
mcp_services\prithvi_burn\.venv\Scripts\python.exe scripts\prepare_clcd_cropped_pairs.py
mcp_services\multidomain\.venv\Scripts\python.exe scripts\evaluate_labelled_change_pairs.py RS-Dataset\CLCD\reassembled-test-120\manifest.json --model bifa_clcd
```

- **T10 新发滑坡。** 使用 GBMT-SLID 的专家滑坡清单栅格作为真值。按标注范围的中心取 1,024 像素窗口，将灾前、灾后 Sentinel-2 L2A 的 12 个波段及 Copernicus GLO-30 地形投到标注的 10 米网格。仅保留双期 SCL 有效且地形有效比例至少为 50% 的原生 256 像素窗口，按图块内的有效标注像素计分。模型使用现有官方 BBUNet 权重和项目固定的 0.50 阈值。
- **布隆迪 Nyempundu。** 使用 2019-11-09 和 2019-12-14 的影像，12 个图块获得 F1 0.238、IoU 0.135、精确率 0.422、召回率 0.166。有效评分覆盖中心窗口 62.8% 的标注像素和 46.4% 的标注滑坡像素，结果只代表可观察区。 [公开事件记录](https://nhess.copernicus.org/articles/22/3679/2022/) [滑坡真值发布](https://zenodo.org/records/17853584) [布隆迪实测](../reports/labelled-task-coverage/gbmt-bbunet-a6fd6cf4/summary.json)
- **意大利 Emilia-Romagna。** 使用 2023-04-13 和 2023-05-23 的影像，覆盖 2023 年 5 月的两轮主要降雨事件。10 个图块的 F1 为 0.062、IoU 为 0.032、精确率为 0.625、召回率为 0.033。有效评分覆盖中心窗口 46.0% 的标注像素和 39.8% 的标注滑坡像素。两地 22 个图块累计 F1 为 0.193、IoU 为 0.107、召回率为 0.124。当前协议下的主要问题是漏检。 [公开事件记录](https://essd.copernicus.org/articles/17/1055/2025/) [两地合并报告](../reports/labelled-task-coverage/gbmt-bbunet-acd6224e/summary.json)

BBUNet 作者公开的训练地理范围包括海地、印度尼西亚、中国、哥伦比亚和日本，原流程使用 ALOS PALSAR 地形与 OmniCloudMask。这次评估使用不同地区和 Copernicus DSM、Sentinel-2 SCL。分数反映这一组外部事件和输入准备条件，具体下降原因需要控制地形和观测差异后再判断。 [作者的输入与训练说明](https://links-ads.github.io/solutions/landslide_segmentation_s2/)

`RS-Dataset/GBMT-SLID` 保存了官方标注包、筛选用的 STAC 目录、每个图块的输入清单和有效区域。目录分别记录布隆迪灾前 2019-10-15 至 2019-12-03、灾后 2019-12-06 至 2020-01-20，以及意大利 Emilia-Romagna 灾前 2023-04-05 至 2023-04-30、灾后 2023-05-18 至 2023-06-15 的候选观测。准备阶段用 10 米目标网格的影像和地形覆盖筛图块，评分阶段校验原始标注和每块的指纹。输入切片准备调用带 HTTP 范围读取库的环境，模型评分使用 BBUNet 环境。 [Sentinel-2 L2A 资产说明](https://github.com/Element84/earth-search/blob/main/docs/collections/sentinel-2-l2a.md) [BBUNet 作者实现](https://github.com/links-ads/igarss-landslide-delineation)

```bat
mcp_services\anychange\.venv\Scripts\python.exe scripts\evaluate_bbunet_events.py --prepare --events Burundi --scenes S2B_35MQT_20191109_0_L2A S2A_35MQT_20191214_0_L2A
mcp_services\anychange\.venv\Scripts\python.exe scripts\evaluate_bbunet_events.py --prepare --events Emilia --scenes S2A_32TQQ_20230413_0_L2A S2A_32TQQ_20230523_0_L2A
mcp_services\bbunet\.venv\Scripts\python.exe scripts\evaluate_bbunet_events.py --events Burundi Emilia
```

这些结果作为各自数据域的评估证据归档。跨数据域的模型排序与 Agent 相对固定流程的增益需用独立对照实验确定。

## 建筑七候选统一参考与调度对照

实验入口为 `scripts/evaluate_building_selection.py`。TinyCD-LEVIR、TinyCD-WHU、SNUNet-C16、BIT、ChangeFormer-LEVIR、MCI 和 DDPM-CD 在相同的原生 RGB256 样本上分别推理，独立进程使用各自既有环境。DDPM-CD 同时固定扩散模型和变化头的指纹。MCI 新增 `rs_mci_detect_buildings`，在原三类 argmax 后提取建筑类别 2，输出二值标签。

本轮沿用已有 LEVIR-MCI 的 24 对参考和 48 对验收，以及 ValaisCD 的 Sierre 24 对参考和 Martigny 128 对验收。总共 224 对影像，每个候选独立执行一次，共 1,568 次模型推理。参考和验收 ID 不交叉，ValaisCD 两组地理区域分开。这些数据都有历史评估记录，因此结果用于策略开发及复验。 [冻结样本和策略](../reports/building-selection-20261207/seven-candidates-v1/study.json)

比较三种策略。固定 TinyCD 使用统一输入检查。规则策略只根据同域参考 F1 与耗时排序，沿用 0.50 的工程门槛。主输出全背景、全前景或失败时，最多请求一个备选，并保留候选转人工。LLM 策略使用同样的可运行候选、参考分数、输入检查和模型调用预算，通过真实 DeepSeek 与原 Lagent 执行选模、掩膜检查和条件复核。

LLM 对照通过指纹验证后的真实预测回放执行工具观察，数据标签和验收成绩均不进入 LLM 上下文。完整的模型输出来自前述实际推理。回放使三种策略面对同一批模型结果，完整 MCP 调用另行验收。耗时分列模型执行与调度，模型初次调用的影响保留，模型加载、数据准备和人工成本另外说明。 [候选成绩](../reports/building-selection-20261207/seven-candidates-v1/candidate_scores.json)

参考集排序在两个验收域都发生变化。LEVIR-MCI 的参考集首位为 SNUNet-C16，F1 0.940，验收为 0.892。ValaisCD 的参考集首位为 ChangeFormer，F1 0.688，验收为 0.127。规则策略在共同接受样本上的 F1 低于固定 TinyCD，并增加模型调用。后续应继续验证多地区参考的代表性、全背景触发复核的必要性及人工成本。该观察保留为策略失效证据。

新增参考保存在实验目录，通过 `--routing-evidence` 显式指定即可运行试验。登记库会保留这些参考和验收成绩及其开发用途，自动推荐资格需要单独验收。现有默认路由参考来自此前配置。

```bat
mcp_services\domain_review\.venv\Scripts\python.exe scripts\evaluate_building_selection.py --output reports\building-selection-20261207\seven-candidates-v1 --register-experiment
agent_runtime\.venv\Scripts\python.exe -m agent_framework.building_policy_experiment reports\building-selection-20261207\seven-candidates-v1 --output-dir reports\building-selection-20261207\seven-candidates-v1\llm-context-v2
mcp_services\domain_review\.venv\Scripts\python.exe scripts\evaluate_building_selection.py --output reports\building-selection-20261207\seven-candidates-v1 --llm-results reports\building-selection-20261207\seven-candidates-v1\llm-context-v2\llm_rows.json --register-experiment
agent_runtime\.venv\Scripts\python.exe scripts\run_mcp_agent.py --review-building --routing-evidence reports\building-selection-20261207\seven-candidates-v1\reference_evidence.json --dataset-id levir-mci --image-before work\cdd-building-eval-20261118\test\A\test_000237.png --image-after work\cdd-building-eval-20261118\test\B\test_000237.png
```

前三条依次准备或校验预测、运行 LLM 策略、汇总三种策略。命令逐行执行，已有完整结果会读取保存记录。第二版上下文明确提供已执行的共同输入检查和固定输出目录，第一版回答保留在 `llm` 与 `summary-context-v1.json` 中，便于追踪上下文遗漏的影响。第二版回答保存在 `llm-context-v2` 中。解析程序允许单个明确决策对象附带说明，并记录格式偏差；缺少明确决策时保留为待人工处理。

新鲜 MCP 推理单独通过 8 个服务发现了 22 个工具，完成实验选模、SNUNet-C16 推理和结果检查。新增 MCI 建筑二值掩膜与原生预测逐像素一致，默认 ValaisCD 分支在推理前停止。 [实际 MCP 验收记录](../outputs/building-seven-validation/cb890c10/summary.json)

`candidate_ready` 的含义是满足本轮输入和掩膜检查、可交付待核验候选。非全背景并不证明预测正确，全背景也可能对应真实无变化区域。0.50 为沿用的参考集工程门槛，不是经过校准的单图正确率。汇总同时报告接受比例、转人工数量和共同接受样本上的 F1；各策略自己的接受子集具有选择差异，不宜直接用于精度排名。

本轮 LLM 按给定的参考 F1 优先规则和复核预算调用工具，验证范围是受约束的选模与复核执行。尚未证明 LLM 可以在未知地区独立判断最佳模型，也未覆盖配准修复、多光谱、SAR 或点云的完整自适应闭环。模型耗时由原生预测记录复用；LLM API 与回放开销单独记录，因此不将两者相加值视为新鲜 MCP 部署的端到端实测时延。

### 第二版上下文的最终结果

176 个案例全部尝试，175 个 Agent 执行完成，1 个因 DeepSeek 代理连接中断失败。工具执行记录中没有参数或工具执行失败。145 个回答使用严格 JSON，8 个在 JSON 后附带说明，22 个回答的说明字段包含不合法转义，按明确的控制字段恢复决策并保留格式偏差。网络失败的回答没有可用决策。另有 2 个最终选择未对应实际主模型的案例，按契约转人工。以上均保留原始执行记录，未通过选择性重跑消除失败。

LEVIR-MCI 的 48 个验收案例中，固定 TinyCD 接受 46 个，规则和 LLM 各接受 18 个。三者共同接受的 18 个案例上，F1 分别为 0.902、0.898、0.898。模型调用次数分别为 46、74、74。规则和 LLM 各转人工的 30 个案例中，有 27 个真值无建筑变化；此统计仅用于事后诊断，没有进入模型选择上下文。

ValaisCD 的 128 个验收案例中，固定 TinyCD 接受 120 个，规则接受 22 个，LLM 接受 20 个。三者共同接受的 20 个案例上，F1 分别为 0.330、0.166、0.166。模型调用次数分别为 120、218、207。规则转人工的 106 个案例中，98 个真值无建筑变化；LLM 转人工的 108 个案例中，100 个真值无建筑变化。

LLM 两个数据域的调度及 API、回放开销合计约 1,098 秒，复用的原生推理成本合计约 67 秒。上述统计未计人工时间、模型加载或数据准备，也没有按硬件单价折算货币成本。当前方案没有显示精度或调用成本优势，全背景复核策略增加了大量无变化样本的人工负担。固定 TinyCD 在 ValaisCD 的分数同样偏低，不能据此宣称它已适用于该地区。

后续改进应先扩大并分地区建立参考集，核验参考排序的稳定性，再验证无变化接受条件和复核触发规则，最后在新增独立数据上比较固定流程、规则与 Agent。当前默认路由保留原有参考；本轮 28 条参考和验收记录以开发用途登记，默认路由资格为 false。 [最终三策略汇总](../reports/building-selection-20261207/seven-candidates-v1/summary.json) [逐样本决策与成本](../reports/building-selection-20261207/seven-candidates-v1/policy_rows.json) [第二版原始 LLM 记录索引](../reports/building-selection-20261207/seven-candidates-v1/llm-context-v2/llm_rows.json)

## 新增外部样本对照（2026-12-08）

`scripts/prepare_external_building_study.py` 在新增评分之前记录样本选择计划并冻结清单。新验收数据为 S2Looking 32 个新原始场景的 64 个 256 像素裁片，以及 ValaisCD-Sion 的 64 个原生裁片。S2Looking 的裁片位置由原始场景 ID 哈希确定，不依据变化标签挑选，也不缩放影像。32 个新场景排除本机历史 S2Looking 清单中使用过的全部原始 ID。开发参考为旧 S2Looking 16 个场景的 32 个裁片和旧 Sierre 24 个裁片，原始场景与新验收组分开。

Sion 位于发布者的 `train.zip`，本项目七套检查点均未声明使用 ValaisCD 进行任务训练，Sion 在此前项目评估中也未使用，因此本轮将其用作外部地理验收。它与旧 Sierre、Martigny 分区不同。源发行版固定为 `dbf58176968d17c964cfda960a314b243f73ca8b`，按范围获取目录和成员，校验 CRC，并记录本地像素 SHA256。S2Looking 从作者公开测试归档按范围读取，同样检查 CRC 和 SHA256。 [ValaisCD 作者划分与标注说明](https://huggingface.co/datasets/EPFL-ECEO/ValaisCD) [S2Looking 作者发布](https://github.com/S2Looking/Dataset)

七套检查点的任务训练来源分别为 LEVIR-CD、WHU-CD 或 LEVIR-MCI，具体权重指纹和来源链接保存在本轮 `training_source_audit.json`。LEVIR-MCI 不再进入本轮最终验收集，WHU-CD 也不作为包含 TinyCD-WHU 的模型池的外部测试域。作者没有公开足够的逐检查点训练图像与地理清单，本轮仅核实声明的数据源差异和本项目历史使用情况，不能宣称已经排除所有预训练或地理重叠。

`scripts/evaluate_external_building.py` 比较固定 TinyCD、开发集选出的最佳固定模型、按数据域参考排序的规则、真实 LLM 调度。最佳固定模型按两个开发参考域的宏平均 F1 选出，平分时按耗时及工具名排序。程序先只打开参考标签并写入 `selection_freeze.json`，然后才打开新验收标签。新增目标标签和评分不进入 LLM 上下文。

本轮研究模式允许所有有参考成绩的候选参与比较，参考 F1 门槛显式设为 0.0。它不代表精度准入标准，也不修改生产默认的 0.50 门槛。全背景、全前景触发一次备选并转人工的策略继续保留，以观察更换数据和加强固定模型基线后的表现。汇总同时保存各策略共同接受子集的评分和全部实际尝试的主预测评分，并报告对应覆盖数量，避免把转人工案例当作正确预测或从精度统计中无声消失。

```bat
mcp_services\anychange\.venv\Scripts\python.exe scripts\prepare_external_building_study.py --output reports\building-external-20261208\frozen-v1
mcp_services\domain_review\.venv\Scripts\python.exe scripts\evaluate_external_building.py --output reports\building-external-20261208\frozen-v1 --live
```

准备程序拒绝覆盖已冻结的 `study.json`。已有清单时直接运行第二条命令，可复用并校验已有原生预测与 LLM 完成记录。权重加载、数据准备和人工复核时间不计入逐图推理成本；LLM 策略的预测回放成本与新鲜 MCP 推理时延分别说明。该批为外部小样本试验，S2Looking 地理组信息不足，Sion 标注来自地图差分并存在时间误差，均需保留适用范围。

### 本轮最终结果

56 个开发参考裁片和 128 个新验收裁片，共产生 1,288 次实际模型推理。四种策略各处理相同的 128 个案例，保存 512 条决策。真实 DeepSeek 与原 Lagent 的 128 个案例均完成执行，模型观察使用经指纹校验的原生预测回放。研究模式 0.0 门槛在观察新测试分数前确定，不能与上一轮 0.50 门槛的试验作同策略因果比较，也不改变默认部署规则。

冻结的全局最佳固定模型为 ChangeFormer。S2Looking 开发参考中，七套配置的 F1 全为 0；参考标签实际包含 13,687 个正像素，所以该结果不能由缺少正类解释。该域排序只能按耗时打破平局，首位为 TinyCD。ValaisCD 开发参考首位为 ChangeFormer。这个排序过程不意味着候选已经达到可用精度。

在不经过输入门控的全部 64 个新 S2Looking 裁片上，TinyCD 的 F1 为 0.0176，ChangeFormer 为 0，七套配置中最高为 TinyCD-WHU 的 0.1435。这个测试集上的事后排名只用于诊断模型覆盖和参考排序失效，不能据此把 TinyCD-WHU 自动改为默认。新 Sion 全部 64 个裁片上，ChangeFormer 为 0.4027，TinyCD 为 0.1735。这是两个数据域的抽样评分，不能外推为完整数据集精度。

共同输入门控后，S2Looking 有 58 个案例进入检测，Sion 有 55 个。对这两个相同集合的全部实际主预测评分，S2Looking 的固定 TinyCD、规则和 LLM 的 F1 均为 0.0176，全局固定 ChangeFormer 为 0；Sion 的规则、LLM 和固定 ChangeFormer 均为 0.3291，固定 TinyCD 为 0。门控与完整样本评分有不同分母，不能混用。

固定 TinyCD 与固定 ChangeFormer 均自动交付 113/128 个候选，其余 15 个因共同输入门控转人工。规则与 LLM 均只交付 12/128 个候选，其中 S2Looking 3 个、Sion 9 个；其余 116 个转人工。两种固定策略各调用模型 113 次，规则与 LLM 各调用 214 次。LLM 与规则的主选择、接受集合和模型调用次数逐案例一致。两域合计 94 个转人工案例的真值无建筑变化；该统计为事后分析，未进入调度上下文。

四种策略共同接受的 S2Looking 3 个裁片上，TinyCD/规则/LLM 的 F1 为 0.0695，全局固定 ChangeFormer 为 0；Sion 9 个裁片上，ChangeFormer/规则/LLM 为 0.3587，TinyCD 为 0。共同接受子集很小，因此主要判断同时参考上述全部已检测案例和覆盖率，不以子集分数证明收益。

LLM 合计约 718 秒的调度、API 和预测回放开销，复用的原生模型推理成本约 31.5 秒。规则的原生推理成本相同，固定 ChangeFormer 约 16.1 秒，固定 TinyCD 约 11.5 秒。未计模型加载、数据准备或人工成本，也未将复用成本称为新鲜 MCP 的端到端时延。

本轮没有证明 LLM 相比规则具有额外收益，复核策略还明显降低自动交付覆盖率、增加调用。相对单一 TinyCD 的 Sion 精度提升，固定 ChangeFormer 同样实现。S2Looking 的模型精度普遍较低，需先补足适用的模型与参考证据；后续应在开发数据上调整无变化接受条件，并用下一批未参与调优的新样本验收。该结论仅针对本轮选模与退化掩膜复核，不包含配准修复、局部精查等完整闭环的收益。

实现相关的 14 项回归检查通过。完整记录包含权重与来源审计、选择冻结文件、原生预测指纹、LLM 问答和四策略汇总。程序额外检查新测试标签路径未进入实际 Agent 历史，默认路由参考保持原有配置。后处理仅修正了按实际输入画像统计门控失败数量的汇总口径，修正前后代码指纹保存在 `implementation.json`，冻结选模与原始 LLM 决策未改动。

```bat
mcp_services\domain_review\.venv\Scripts\python.exe scripts\validate_external_building_experiment.py reports\building-external-20261208\frozen-v1
```

[四策略汇总](../reports/building-external-20261208/frozen-v1/summary.json) [模型与数据训练来源审计](../reports/building-external-20261208/frozen-v1/training_source_audit.json) [选择冻结记录](../reports/building-external-20261208/frozen-v1/selection_freeze.json) [本轮验收](../reports/building-external-20261208/frozen-v1/validation.json)

## 建筑模型原数据集核对与同实现外部复验（2026-12-08）

本轮先检查七套建筑权重配置在各自原数据域的表现，再由同一已加载实例测试冻结的
外部影像。SNUNet-C16 另分整图和裁片两种协议，因此共有八个测试配置，不是新增
了一个模型。测试直接调用模型后端，不经过 Agent 选模、质量门控、配准或后处理，
用于核对推理实现及跨域表现。测试标签不用于改变权重、阈值或默认路由。

### 数据及协议

LEVIR-CD 使用作者 test.zip，MD5 为 `07d5dd89e46f5c1359e2eca746989ed9`，文件大小
496,305,323 字节。128 对原始 1024 影像按原字节提取，另完整切成 2,048 个无重叠
256 窗口，不缩放、不筛正样本。核验程序逐张比较裁片和原图窗口。原标签除 0、255
外包含 34 个值为 156、35 个值为 254 的像素，保留原样，分别按各作者规则计分：
TinyCD 大于 0 为正；BIT、ChangeFormer、DDPM-CD 对应整数化后仅 255 为正；
C16 使用 Open-CD 的二值化规则。微小标签语义差异须保留，不能通过统一重写标签
宣称逐位复现原流程。 [LEVIR 作者发布](https://justchenhao.github.io/LEVIR/)
[归档校验参考](https://docs.torchgeo.org/en/v0.6.0/_modules/torchgeo/datasets/levircd.html)

MCI 使用原 test.txt 全部 1,929 对，核对原始数据归档和提取文件，按背景、道路、
建筑三类计 mIoU，另提取建筑类别计二值 F1。此次不评价变化描述指标。
TinyCD-WHU 使用已核验公开镜像的完整 744 对测试划分；作者预处理下载页要求登录，
尚未取得可认证的原分包和原始 WHU 训练图实现，三处键名映射继续明确保留。
因此 WHU 的结果是该镜像上的兼容性核对，不能以接近论文分数代替来源核验。

外部数据沿用之前冻结的 S2Looking 64 个裁片和 ValaisCD-Sion 64 个裁片，全部计分，
不套用上一轮质量门控。S2Looking 64 裁片来自 32 个原始场景，不能当成 64 个独立
地区。该批标签已经在前次实验中查看，本次用途是实现修正后的复验，不是新增盲测。
C16 整图协议在外部裁片上按原 resize 规则放大后恢复 logits 网格，单列结果，
不改变 MCP 的原生 256 输入契约。

### 实现核对

修正 MCI、C16、DDPM-CD 的预处理，使输出为原测试 DataLoader 所用的连续 NCHW。
DDPM-CD 原先非连续内存排列会改变固定种子噪声与像素的对应关系，不能仅凭输入
张量数值相等判断推理相同。MCI 和 C16 也可能因 CUDA 计算路径出现小数值差异。
原权重和网络保持不变，C16 的旧 CDD-C32 路径保持原实现。

八配置各选择 4 个同域和 4 个外部真实样例进行原测试路径数值核对。变换直接使用
原测试方法；C16 用固定作者源码另行实例化 backbone；DDPM 比较完整特征与保留
特征循环。数值核对关闭 TF32、开启确定性 cuDNN，全部 64 次 Mask 差异为 0。
全量评估另恢复并记录部署默认精度选项。这验证变换、输出路径和网络数值对应，
不等于重建完整旧版训练评估框架。36 项原工具回归与 6 项预处理回归均通过。

### 已完成的原数据域结果

以下为全划分累计像素的建筑变化 F1，不能把不同数据集的分数作统一模型排名：

- TinyCD-LEVIR：LEVIR-CD 2,048 裁片，F1 **91.066%**。
- TinyCD-WHU：WHU 公开镜像 744 对，F1 **91.742%**，来源限制如上。
- BIT：LEVIR-CD 2,048 裁片，F1 **89.941%**。
- ChangeFormer：LEVIR-CD 2,048 裁片，F1 **90.400%**。
- MCI：LEVIR-MCI 1,929 对，建筑 F1 **90.110%**，道路 F1 **88.602%**，三类 mIoU **86.545%**。
- SNUNet-C16：LEVIR-CD 128 整图，F1 **91.359%**；另测 2,048 裁片，F1 **91.078%**。
- DDPM-CD：LEVIR-CD 2,048 裁片，F1 **90.867%**、IoU **83.263%**；外部 S2Looking/Sion 的 F1 分别为 **0.931%/2.373%**。

TinyCD 作者表中 LEVIR/WHU F1 分别为 91.05%/91.74%，C16 作者 Open-CD 表为
91.35%。本轮对应结果接近这些数字，但不把近似视为完全同环境复现。
MCI 论文多任务结果 mIoU 为 86.43%，本轮单个下载权重为 86.545%，相差约 0.115
个百分点；未进行论文建议的五次训练取平均。BIT、ChangeFormer 原 `best_val_acc`
实际记录的是包含背景的宏平均 F1，不能和建筑前景 F1 或像素准确率混用。
其本轮宏平均 F1 与文件内所记最佳值的差约为 +0.01285、-0.000019 个百分点。
[TinyCD 作者结果](https://github.com/AndreaCodegoni/Tiny_model_4_CD#results)
[C16 作者模型库](https://github.com/likyoo/open-cd/blob/790a1972b538baaaffd4c3022a4d9afaa3f861e5/configs/snunet/README.md)
[MCI 论文](https://arxiv.org/html/2403.19646v3)

### 结论边界与记录

公开配置显示 BIT、ChangeFormer 使用 test 作验证；C16 的 val/test 同指 test，
并按验证 mIoU 选最佳权重。因此这些只能称为公开测试基准核对，不能称为完全
不参与权重选择的独立盲测。DDPM-CD 按发布的三时间步 `[50,100,400]` 运行，
仍沿用部署的逐对 seed=0，未重现原脚本连续随机流，不保证论文数值逐位相同。

已经完成的配置在原数据域约 0.90 的 F1，并没有转化为外部数据同等精度。例如
TinyCD-LEVIR 在全部 S2Looking 裁片上的 F1 为 0.0176，在 Sion 为 0.1735；
ChangeFormer 分别为 0 和 0.4027；修正后的 MCI 分别为 0.0475、0.1446。
这支持“当前输入准备及推理协议下跨域性能明显下降”的判断，不能单独据此把原因
全部归于模型结构、图像质量、配准或某一处适配错误。逐版本掩膜比较另行保留，
历史结果不会被覆盖成当前版本结果。后续调度所用参考仍须从开发数据建立，
本批测试分数全部禁止自动成为路由参考。

这批 S2Looking 的 64 裁片只有 20 个含标注建筑变化，Sion 的 64 裁片只有 7 个；
正像素比例分别为 1.546% 和 0.132%。全部预测背景也能取得 98.454% 和 99.868%
的像素准确率，因此不以高背景占比下的准确率判断模型可用。应结合变化前景 F1、
IoU、召回率、误检以及正样本和地理覆盖量；这批外部裁片不足以代表完整数据集。
[外部标签构成诊断](../reports/official-baselines-20261208/full-v1/external-label-diagnostics.json)

执行以下命令可准备或校验数据、恢复同身份的评估，再逐像素复算与核验结果。
使用已安装环境，无需 API Key。命令在 CMD 中逐条执行。

```bat
mcp_services\anychange\.venv\Scripts\python.exe scripts\prepare_official_building_data.py
mcp_services\domain_review\.venv\Scripts\python.exe scripts\evaluate_official_building_baselines.py
mcp_services\domain_review\.venv\Scripts\python.exe scripts\validate_official_building_baselines.py
mcp_services\domain_review\.venv\Scripts\python.exe scripts\compare_official_baseline_versions.py
```

每配置保存权重、实现与输入文件 SHA256、原测试路径数值核对、逐图 Mask、混淆计数
和成本。完整验收文件通过前，登记库构建器不会导入新成绩。验收还会检查当前服务
实际解析的权重与冻结记录一致，避免文件名相同却使用了另一份检查点。
本轮八配置全量完成，共 13,041 次原域、1,024 次外部推理，共 **14,065 次**。
所有保存的二值 Mask 已重新计分并通过指纹核验，64 次数值对照的 Mask 差异均为 0。
原算法与预处理 42 项回归、登记库和路由相关 13 项回归均通过。24 条新评价以测试
或复验用途登记，未提升任何模型的默认路由资格。
[协议审计](../reports/official-baselines-20261208/protocol_audit.json)
[完整结果目录](../reports/official-baselines-20261208/full-v1)
[全量汇总](../reports/official-baselines-20261208/full-v1/summary.json)
[逐像素与来源验收](../reports/official-baselines-20261208/full-v1/validation.json)
[回归检查](../reports/official-baselines-20261208/regression-summary.json)
