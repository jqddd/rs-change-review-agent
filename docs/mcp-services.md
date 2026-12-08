# 遥感变化检测 MCP 服务

2026-12-07 新增登记库候选筛选工具 `rs_select_change_tools` 和 MCI 二值建筑接口 `rs_mci_detect_buildings`，当前默认配置包含 28 个服务、62 个工具，`domain_review` 提供 9 个接口，`mci_road` 提供 4 个接口。输入前置检查、状态及证据范围见 [登记库与筛选说明](registry.md)。下文保留各阶段接入记录。

目前共有十八个stdio MCP服务、二十个工具：T07有初始化/更新两个工具，T18有自动/单点两个工具。T01–T05为图像模型，T06–T09为产品/时序/SAR/光谱规则，T10为滑坡，T11–T14为损毁/SAR一般变化/MATLAB异构变化/多光谱城市变化，T15–T18补充高光谱CVA、历史COLD、三维M3C2及AnyChange首版。每个服务各有uv项目、锁文件和 `.venv`，共享下载缓存和结果契约，不共享 `site-packages`。各批次说明见 `docs/mcp-t03-t05.md`、`docs/mcp-t06-t09.md`、`docs/mcp-t10.md`、`docs/mcp-t11-t14.md`、`docs/mcp-t15-t18.md`。

算法服务化之上现增加了统一 Lagent ReAct + MCP 客户端入口，见 [Agent 使用说明](mcp-agent.md)。它能动态发现工具、校验参数、执行独立算法进程、回传结果并记录调用预算与证据。原 `chat_deepseek.py` 的调用方式不会被自动更改。完整场景复核策略、真实 LLM 选路效果与固定流程对比实验仍需独立验收。

## 已提供的入口

- `mcp_services/tinycd/server.py`：`rs_tinycd_detect_buildings`，采用 TinyCD 的 LEVIR-CD 权重。
- `mcp_services/mci_road/server.py`：`rs_mci_detect_roads`，采用 MCI 的 LEVIR-MCI 权重。
- `mcp_services/changeformer_dsifn/server.py`：`rs_changeformer_detect_mixed_changes`，采用 DSIFN 专用任务权重。
- `mcp_services/mambascd_second/server.py`：`rs_mambascd_detect_semantic_changes`，采用 SECOND 专用任务权重，原生输入 512×512。
- `mcp_services/forest_change/server.py`：`rs_forestchat_detect_forest_changes`，采用 Forest-Change 专用森林权重。
- `mcp_services/dynamicworld_transition/server.py`：`rs_dynamicworld_detect_crop_conversions`，处理已导出的多期DW概率产品。
- `mcp_services/sccd_monitor/server.py`：`rs_sccd_initialize_monitor`、`rs_sccd_update_monitor`，官方S-CCD点时序监测。
- `mcp_services/sar_flood/server.py`：`rs_sentinel1_detect_new_flood`，预处理SAR上的新增淹没候选。
- `mcp_services/burn_change/server.py`：`rs_dnbr_detect_burn_changes`，双期NIR/SWIR2光谱变化候选。
- `mcp_services/bbunet/server.py`：`rs_bbunet_detect_new_landslides`，官方BBUnet任务权重，双期S2 L2A加已准备的高程/坡度/坡向。
- `mcp_services/changeos/server.py`：`rs_changeos_assess_building_damage`，官方ChangeOS-r18，双期1024 RGB定位及损毁等级。
- `mcp_services/sar_change/server.py`：`rs_sar_detect_general_changes`，显式单位/轨道/几何约束的SAR一般变化。
- `mcp_services/irg_mcs/server.py`：`rs_irg_mcs_detect_heterogeneous_changes`，原MATLAB/图割异构变化，全有效裁片。
- `mcp_services/fc_siam_diff/server.py`：`rs_fc_siam_diff_detect_urban_changes`，公开复现的13波段L1C城市变化，整景统计后裁96窗口；不提供S1/S2融合。
- `mcp_services/hyperspectral_cva/server.py`：`rs_cva_detect_hyperspectral_changes`，同波长/尺度的高光谱CVA与实验阈值。
- `mcp_services/cold_monitor/server.py`：`rs_cold_detect_historical_breaks`，官方COLD六光谱密集点时序回顾。
- `mcp_services/m3c2/server.py`：`rs_m3c2_detect_geometric_changes`，官方CloudCompare插件的点级距离/LOD95/显著几何变化。
- `mcp_services/anychange/server.py`：`rs_anychange_detect_candidates`、`rs_anychange_query_point`，SAM ViT-B类无关自动及单点候选。
- 各服务另有只读能力说明资源，可通过 `resources/list` 发现；不暴露通用训练或测试入口。
- 不暴露训练、测试、任意 Python 执行或任意权重下载功能。

MCI 道路工具先对原始三类输出做 argmax，再取原类别 `1=道路变化`。它输出的二值 Mask 为 `0=非道路变化、1=道路变化`；不能把这个二值编码与原 MCI 三类 Mask 直接混用。

## 文件放在哪里

- 服务环境：`mcp_services/<算法服务名>/.venv`，十八个服务各自独立；T13另需MATLAB/工具箱/MEX，T17另需官方CloudCompare/M3C2便携运行时。
- uv 程序：`work/mcp-tooling/bin/uv.exe`；Python：`work/uv-python`。
- 下载缓存：`work/uv-cache`、`work/pip-cache`，临时文件：`work/mcp-temp`，都在项目所在 D 盘。
- 集中权重：`RS-Weight/<算法服务名>/`。T01/T02 保留已有原位置，并采用同盘硬链接；T03–T05 的权重直接放入各自集中目录。T06–T09 无神经网络权重。
- 不要直接修改硬链接任一路径的文件内容；更换版本请使用新的文件名并重启服务。新任务的已验证权重使用固定 SHA256 检查，不能用同架构的其它数据集权重代替。
- `RS-Dataset` 是集中数据目录。T03/T04/T05 的默认样例分别放在 `RS-Dataset/mcp-smoke/t03`、`t04`、`t05`；其中 T04 明确为合成功能样例。T01/T02 仍可使用现有 `Multi_change/demo_images/A.png`、`B.png`。
- T06–T09 的默认清单与输入放在 `RS-Dataset/mcp-smoke/t06` 至 `t09`。T06/T08/T09为合成栅格；T07有作者公开农业点时序及合成检查。T06–T09不需要神经网络权重。
- T10合成清单放在 `RS-Dataset/mcp-smoke/t10`，官方权重及安全张量副本在 `RS-Weight/bbunet`；它需要多光谱和地形GeoTIFF，不接受两张RGB PNG。
- T11–T14合成清单放在 `RS-Dataset/mcp-smoke/t11` 至 `t14`；T11/T14权重在 `RS-Weight/changeos` 和 `RS-Weight/fc_siam_diff`。T13原生GC包在本地 `work/t13-implementation/GC`，保留其许可并可按算法目录准备脚本恢复。
- T15–T18清单放在 `RS-Dataset/mcp-smoke/t15` 至 `t18`；默认合成/受控输入，T16另有作者公开点序列。T18官方SAM ViT-B权重在 `RS-Weight/anychange`；T17原生程序在 `work/t17-implementation/CloudCompare`，不安装系统。
- 验证记录：T01–T05在 `reports/mcp-services-20261128`，T06–T09在 `reports/mcp-t06-t09-20261128`，T10在 `reports/mcp-t10-20261128`，T11–T14在 `reports/mcp-t11-t14-20261129`，T15–T18在 `reports/mcp-t15-t18-20261129`；临时协议目录 `work/mcp-validation`。

权重、环境、下载缓存和临时输出已加入忽略规则。各服务的 `uv.lock` 需要随代码保留。

## 本机已完成环境安装

以后在另一台机器复建，可在项目根目录的 PowerShell 运行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_mcp_services.ps1
```

脚本只在项目内安装 uv 和创建环境，不更新已有 Conda 环境，也不自动下载全部模型权重或数据集。首次需要下载 Python 3.11 和对应 PyTorch wheel。算法复用同一 PyTorch 下载缓存，通过硬链接复用文件，但仍有各自独立的依赖清单和环境；例如 MambaSCD 固定 timm 0.4.12，其它相关服务使用 0.9.12。也可以传入 `-Python "已有Python3.11的绝对路径"`；这不继承该 Python 环境的包。仅安装一个服务时可以传 `-Service mambascd_second` 等。

本版固定Python3.11与MCP Python SDK1.30.0。神经模型使用torch2.1.2+cu121，经典算法不依赖PyTorch；S-CCD与COLD因官方wheel要求分别隔离在NumPy2.0.2环境，其余数值环境以各自锁文件为准。T13另需MATLAB/工具箱/MEX，T17另需官方CloudCompare/M3C2。SDK1.x为维护线，不混用2.x API。

锁文件记录依赖和下载哈希；安装使用 `uv sync --frozen`，客户端启动使用 `uv run --frozen --no-sync`，推理时不自动安装包。

## 连接客户端

项目级Codex注册文件 `.codex/config.toml` 已登记十八个本地服务。其它兼容客户端参考 `configs/mcp/servers.example.json`，Codex示例为 `configs/mcp/codex.example.toml`。绝对路径迁移机器时需修改；原生依赖另按对应算法文档恢复验证。

客户端会通过配置启动服务进程，再进行 `initialize → tools/list → tools/call`。stdio 服务没有供浏览器打开的 HTTP 地址，不需要开端口。手工启动后等待标准输入是正常现象。协议消息走 stdout，模型打印和日志走 stderr。

项目级配置在受信任的项目生效。保存后需要重新加载 MCP 服务/客户端；本次用 SDK 客户端和 Inspector 验证了配置中的启动方式，未宣称当前对话已经热加载了新工具。配置机制见 [OpenAI 官方说明](https://learn.chatgpt.com/docs/extend/mcp?surface=cli)。

T01–T05服务环境配置如下；其他任务的设备、固定权重和原生运行时规则见相应批次使用说明：

- `RS_DEVICE=auto`：优先使用可用 CUDA，否则 CPU；也可以固定 `cpu` 或 `cuda`。显式要求 CUDA 而不可用时会报错，不悄悄改成 CPU。
- `RS_NUM_THREADS=4`：CPU 计算线程数，必须为正整数。
- `RS_WEIGHTS_ROOT`：可选的集中权重根目录，默认项目内 `RS-Weight`。
- `RS_WEIGHT_PATH`：单个服务可选的权重绝对路径，优先级最高。

权重、设备通过服务配置固定，不作为 LLM 可以任意修改的工具参数。

## 如何实际调用

T01–T05图像模型使用下面三个参数，路径都是 MCP 服务所在电脑上的绝对路径：

```json
{
  "image_before": "D:/AIProjects/Change-Agent/Multi_change/demo_images/A.png",
  "image_after": "D:/AIProjects/Change-Agent/Multi_change/demo_images/B.png",
  "output_dir": "D:/AIProjects/Change-Agent/outputs/mcp"
}
```

图像模型每次在 `output_dir` 下创建唯一子目录，返回：

- `mask_label.png`：单通道 `uint8`，标签只有 0/1，用于后续比较、统计。
- `mask_viz.png`：独立彩色预览，建筑前景红色、道路前景黄色。
- `result.json`：本次输出文件引用、标签含义、像素坐标、耗时、设备、权重 SHA256、输入引用等。

成功结果同时提供 MCP `structuredContent` 和兼容 JSON 文本，包含 `schema_version/run_id/summary/artifacts/diagnostics/warnings/elapsed_seconds/provenance`。错误输入或运行失败通过 MCP `isError=true` 返回，不把错误字典伪装成成功结果。原 `docs/tool-contract.md` 的内容字段被保留；MCP 使用自身错误机制，不返回 Lagent 专属 `ActionReturn` 对象。

T01–T05输入必须为 **RGB、PNG/JPEG、已经空间对齐的双时相图像**。T04要求原生 **512×512**，其余四个图像模型要求 **256×256**。服务不自动缩放、变换通道、配准或修复影像。无地理信息时只报告像素数，不报告平方米；二值变化不代表一定是新增或拆除，也不直接等于建筑栋数。T04额外返回两期变化区域语义图和转换图。

T06–T18采用 `analysis_manifest/output_dir` 清单接口，T07更新另需 `state_path`。输入是产品、波段、地形、日期/质量、时序或点云，不能通用替换为RGB。栅格保留CRS/transform/NoData，255不可当变化；T16为分段/轨迹/断点，T17为带坐标/索引及无效标记的点表，T18含可重叠候选Mask集合。详见各批次说明。

## 无需大模型和 API Key 的验证

在项目根目录运行以下 PowerShell 命令，可以验证前五个图像模型服务。未指定输入时使用每个任务自己的默认样例：

```powershell
.\work\mcp-tooling\bin\uv.exe --directory .\mcp_services\tinycd run --frozen --no-sync python ..\..\scripts\validate_mcp_services.py --server all --device cuda --repeat 2
```

改为 `--device cpu` 可检查 CPU；加 `--skip-inference` 只检查协议和参数，不加载模型。报告路径会显示在终端中。

T06–T18十三个清单服务使用 `scripts/validate_manifest_mcp_services.py --server all`，请在带rasterio的环境运行。分批用 `--server t11-t14` 或 `--server t15-t18 --timeout-seconds 600`；只查元数据和错误输入用 `--skip-analysis`。T10/T11/T14/T18支持显式`--device cpu/cuda`，经典算法仍用CPU。无需LLM或API Key。

单元与协议检查按各自环境运行，避免在一个环境中直接发现所有异构依赖的测试：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_mcp_checks.ps1 -Scope all
```

初始T01/T02验证记录为 `reports/mcp-services-20261128/README.md`，T03–T05为 `reports/mcp-t03-t05-20261128/README.md`，T06–T09为 `reports/mcp-t06-t09-20261128/README.md`，T10为 `reports/mcp-t10-20261128/README.md`，T11–T14为 `reports/mcp-t11-t14-20261129/README.md`。只读能力问答候选位于 `mcp_services/evaluations`；本次没有借用DeepSeek API执行自主调度评测。

## MCI 的兼容处理

原网络文件和冻结评估适配器没有修改。新适配层仍构建原 Encoder、AttentiveEncoder 和 Decoder，全部当前参数必须按名称和尺寸严格加载；原 checkpoint 多余的 neck 参数按原实现忽略，并记录数量。

CPU 支持只把当前 neck 实例的两个位置索引从写死 `.cuda()` 改为跟随输入设备，保留原位置嵌入计算。Caption decoder 仍驻留，但不执行描述生成，也不承诺描述分支支持 CPU。

为了跳过随后会被完整 MCI 权重覆盖的 ImageNet 初始化，加载原 SegFormer 源码时只移除两个初始化专用 OpenMMLab import，网络定义与 forward 不变。若误调用那两个初始化辅助函数会立即报错；没有向环境安装假的 mmcv/mmseg 包。对比记录同时保留 GPU Mask 一致性和 CPU/GPU 的少量差异，不能用一次样例把所有输入都认定为严格数值等价。

## 后续扩展

新增能力沿用“独立算法实现 + 独立MCP uv项目 + 统一结果契约”，确认实际运行后登记。十八个服务仍各有范围：T11光学-SAR备用、T14十波段/融合、T15高光谱学习增强、T16年度LandTrendr、T17三维语义/可靠体积、T18更大骨干等未全部覆盖。质量检查、错位检查和配准校正现有实现未在本批改为MCP。

模型准确率、跨数据集泛化、何时复核及模型选择收益，需要独立场景评估。服务能被调用不等于 Agent 已经具备有效的自适应调度。

## 2026-12-05：建筑多数据域第一批

新增 `tinycd_whu`（WHU-CD，原生256RGB）与 `changer_s2looking`（S2Looking，原生1024RGB）两个独立候选服务。原TinyCD-LEVIR入口保留。默认注册配置增加到20服务/22工具，任务类别仍为T01–T18。权重、环境安装、兼容适配、真实调用记录与精度限制见 [建筑多数据域说明](building-domain-models.md)。

## 数据域复核服务

`domain_review` 提供 8 个 MCP 工具，涵盖双期画像、数据集检索、域匹配、模型检索、建筑证据路由、结果质量检查、候选分歧比较和有标注栅格评分。画像器保留输入和网格证据，检索区分路由参考与留出测试。模型实际推理仍由对应的环境执行。 [工具范围与验收](domain-review.md)

场景 C 新增统一入口及模型备选。默认注册配置包含 28 个服务和 60 个工具，其中 Landslide4Sense 与 BRIGHT 当前不可运行。 [场景 C 接入和运行说明](scene-tool-integration.md)
