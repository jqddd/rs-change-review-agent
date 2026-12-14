# 场景 C 工具接入

默认 Agent 目录覆盖 T01–T18 及场景 C 的网格、质量、配准、预处理、检测、掩膜复核和统计。相同依赖的检测服务复用锁定环境，各自在独立子进程加载模型。工具通过 [Agent 服务配置](../configs/agent/services.json) 注册。

## 输入与预处理

- `rs_inspect_pair_grid` 读取双期网格、波段与 NoData 信息。 `rs_check_image_alignment` 检查整体平移。
- `rs_prepare_pair_tiles` 切分 RGB8 图像并记录共同有效区。像素坐标图像要求确认对齐。带地理信息的 T2 按 T1 元数据协调网格。经配准校正产生的 PNG 一并传递 `valid_after`。每次接收至多 256 个图块。
- `rs_check_image_quality` 量测亮度、裁剪、纹理和清晰度。 `rs_correct_image_registration` 使用相位相关与 ECC 校正整体平移。证据不足时返回停止状态和诊断。
- `rs_match_image_histograms` 匹配全有效 RGB256 的辐射分布。 `rs_denoise_image` 支持 NLMeans、双边、中值和高斯。 `rs_sharpen_image` 使用反遮罩锐化。三项操作均生成保留坐标的新影像。

## 检测、复核与统计

- 新注册 SNUNet-C16（LEVIR-CD 建筑）、SNUNet-C32（CDD 一般变化）、DDPM-CD（LEVIR-CD 建筑）、BIT（LEVIR-CD 建筑）和 ChangeFormer-LEVIR（建筑）。模型输入是原生全有效 RGB256。ChangeFormer-DSIFN 继续支持混合地物任务。
- MCI 增加 `rs_mci_detect_semantic_changes` 和 `rs_mci_describe_changes`。三分类标签为 0 背景、1 道路、2 建筑。描述为整对影像的英文预测。
- `rs_tinycd_detect_tiles` 读取切块清单并写出同批次的预测覆盖记录。 `rs_restore_change_mask` 使用两份清单回填 T1 网格。边缘补齐块与部分有效块跳过，回填后是 255 NoData。
- `rs_tinycd_measure_flip_stability` 返回 TinyCD 原预测、翻回同一网格的预测副本和未校准 sigmoid 分数。 `rs_review_change_mask` 检查连通域、候选分歧和像素熵，可生成 sieve、去小前景和填孔候选。TIFF 保留网格与无效区，PNG 需要有效区声明。候选的采纳由后续流程决定。
- `rs_summarize_change_statistics` 用 `questions` 和 `inputs` 清单计算变化像素、图斑、ROI、前后裁图、矢量和分区统计。平方米依赖明确的像元面积或有效投影网格。

网格、预处理、复核和统计复用搭档分支的实现，来源提交分别为 `39d6240`、`5233e8e`、`ec31987` 和 `03dc0f8`。面向统计的 MCI 描述通过独立 MCP 工具调用。

## 本机接入检查

在仓库根目录执行。发现工具无需 API Key。

```bat
agent_runtime\.venv\Scripts\python.exe scripts\run_mcp_agent.py --list-tools
mcp_services\scene_review\.venv\Scripts\python.exe scripts\validate_scene_tool_integration.py --part scene --device cpu
mcp_services\scene_review\.venv\Scripts\python.exe scripts\validate_scene_tool_integration.py --part detectors --device cuda
```

本机发现了 28 个服务、60 个工具，新增的 20 个工具均至少成功调用一次。场景 C 检查使用合成位移与边缘用例验证 NoData 交接，检测工具使用现有演示影像，仅验证接口。原 Lagent 另用预设调用顺序串通了质量检查、GeoTIFF 掩膜复核与统计。 [完整服务目录](../outputs/mcp-agent/20261205-214122-ff969f39/catalog.json) [切块到统计记录](../outputs/mcp-scene-integration/1ebcc8eac1/summary.json) [Lagent 调用记录](../outputs/mcp-scene-integration/lagent-e4df081e/invocations.json)

新机器用 [环境安装脚本](../scripts/setup_mcp_services.ps1) 同步锁定依赖。SNUNet 回退到 `algorithms/snunet/checkpoints`，DDPM-CD 回退到 `algorithms/ddpm_cd/checkpoints`，BIT 和 ChangeFormer-LEVIR 回退到各自的 `checkpoints/best_ckpt.pt`。也支持 `RS-Weight` 下同名算法子目录。DDPM-CD 同时需要扩散特征模型和变化检测头权重。 [SNUNet 权重说明](../algorithms/snunet/WEIGHTS.md) [DDPM-CD 权重说明](../algorithms/ddpm_cd/WEIGHTS.md)

Landslide4Sense 已注册，官方 checkpoint 下载仍遇到 TLS 握手中断。BRIGHT ChangeMamba 已注册，公开权重与已核对的网络实现无法严格匹配。两项均在能力信息中标为不可用。 [Landslide4Sense 发布库](https://github.com/iarai/Landslide4Sense-2022) [BRIGHT 权重发布](https://zenodo.org/records/15479555)

建筑证据路由依旧使用已有验证记录。新增工具可通过 Agent 的 MCP 目录按需调用，其推荐和排序留待统一评估。

## 场景 C 托管复核流程

现有 `run_mcp_agent.py` 的 `--review-scene` 模式处理原生、全有效 RGB256 像素网格的建筑变化。它依次读取网格、检查质量、确认配准，再复用已有的数据域证据路由。默认每对影像最多调用 14 次 MCP 工具。

- 检出整体错位时尝试一次 ECC 校正。输出仍全有效时复查对齐。校正产生无效边缘时保留派生影像和有效区，转人工复核。
- 配准证据不足时默认停止。仅在有独立依据时传入 `--confirm-alignment`，并保留该声明。已确认错位仍走校正分支。
- 掩膜出现小于 16 像素的图斑或退化输出时，使用证据匹配的备选模型复查一次，保存原掩膜、备选和分歧。阈值是待验证的工程规则。当前保留两个候选供审查，尚无自动替换规则。
- 满足流程的接受条件时，输出候选变化 Mask、T1 有效覆盖、像素及图斑统计。停止时记录原因和已产生的证据。

Windows CMD 在项目根目录运行下列示例。该模式通过固定规则调度真实 MCP 工具，无需 DeepSeek Key：

```bat
agent_runtime\.venv\Scripts\python.exe scripts\run_mcp_agent.py --review-scene --dataset-id levir-mci --confirm-alignment --image-before work\cdd-building-eval-20261118\test\A\test_000237.png --image-after work\cdd-building-eval-20261118\test\B\test_000237.png
```

运行目录中的 `scene_review.json` 是流程结果，`invocations.json` 是实际调用轨迹。返回码 0 表示产生候选，2 表示转人工复核。链接的示例采用本机准备的 LEVIR-MCI 数据。

正常样本实际生成 1,177 个候选变化像素和统计。分支检查覆盖合成错位后的无效边缘、对齐未知、预算耗尽，以及真实影像中小图斑触发的一次备选检测。 [正常运行](../outputs/mcp-agent/20261205-221001-f18e1e2b/scene_review.json) [分支检查](../outputs/mcp-scene-orchestration/b2b21c10/summary.json)
