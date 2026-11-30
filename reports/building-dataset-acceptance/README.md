# 场景 C 验收：工具体系、MCP 和 Agent 实跑

## 指定检测后端的集成复测（2026-12-01）

后续客户用例验证了两项交付约束。仅质检和交人工的请求只运行网格与质量检查。面积请求由模块七生成数值或 `missing_scale`。S2Looking 演示块的 1,873 个变化像元，在确认每像元 0.25 平方米时输出 468.25 平方米，在赋予 2 米 × 3 米投影格网的测试 GeoTIFF 上输出 11,238 平方米。尺寸不确定或随后撤回时保留像素统计。受控模块分支 18 项全部通过并经文件审计。

明确要求整景切块、逐窗质检和对齐、检测与原位拼接时，Agent 使用模块一的批处理接口。该接口固定 TinyCD，只接受整块有效、无填充的规则 RGB 图块。每个窗口先检查再进入批推。回填后验证原图尺寸、变换、编码及有效区，再由模块六保留掩膜、模块七统计。对照请求则保留各后端输出，并为每份掩膜单独调用模块七的 `stats_measure`。

建筑复核入口现支持明确指定 TinyCD、BIT 或 SNUNet，也可由调用方传入 `--building-backend`。下表的模块五固定 TinyCD 描述对应初版验收。三种后端沿用同一套网格、质量和对齐检查，复核与统计接收本次实际生成的 mask。运行记录的 `review.evidence.backend` 标识模型，原版统计工具中的 `scheme=tinycd` 表示背景为 0、建筑变化为 1 的编码。客户明确要求分别用两个后端时，Agent 在同一已检查输入上分别调用，保留各自的 mask、变化像素和分母。

同一 S2Looking 图块有 65,536 个有效像素，独立标注有 3,354 个变化像素。真实 DeepSeek 与原版 MCP 完成三条链路，逐文件复核均通过。BIT 预测 749 个变化像素、4 片，SNUNet 预测 0 个、0 片，TinyCD 预测 1,873 个、2 片。SNUNet 在该例漏掉了全部标注变化。19 个固定样本另行复跑，2 例在网格检查、9 例在质量检查、8 例在对齐检查后停止，独立审计错误 0。单块入口在整景上转人工。

在文末准备好的 PowerShell 环境中，选择已配置的 BIT 服务，即可从客户请求复跑至交付，并独立核对模块五、六、七的文件路径、决策指纹和像素数。

```powershell
$tile = 'outputs/mcp-dataset-demo-fixtures/000'
& $py scripts/run_mcp_agent.py --config $cfg --services pair_grid,quality_registration,bit,change_review,change_statistics --output-dir outputs/mcp-backend-final/bit --max-calls 14 --max-turns 18 --image-before "$tile/A.png" --image-after "$tile/B.png" --question '请用 BIT 复核这两张影像里的建筑变化。不要去除小斑块，按原始预测告诉我变化占比和片数，给我一份报告。'
$run = Get-ChildItem outputs/mcp-backend-final/bit -Directory | Sort-Object Name | Select-Object -Last 1
python scripts/audit_backend_handoff.py (Join-Path $run.FullName agent_result.json) bit
```

**验收判断。** 团队可现场展示“用户提出建筑变化问题 → 自有 Lagent 发现并调用 MCP → 检测与复核 → 输出可复查的统计报告”。这次也直接测到了业务边界：固定的 19 个输入均在检测前转人工，筛选的 3 个演示图块完成交付，其中一个图块的真实变化被模型全部漏掉。

## 按模块讲解

| 模块 | 已接入的算法或方法 | MCP 服务及入口数 | 框架内可核查的行为 |
|---|---|---|---|
| 一　数据与坐标 | GDAL/Rasterio 读取网格，按窗口切块，按位置回填 | `pair_grid`，4 | 单块先查两期网格。受控链路还验证了切块、逐块预测、边缘填充跳过与回填。 |
| 二　图像质量 | 亮度、饱和、拉普拉斯方差、Tenengrad 梯度及分块比较 | `quality_registration` 中的 1 个入口 | 返回带时相的告警。缺少适用修复条件时交给人工判断。 |
| 三　错位与配准 | 相位相关检查平移，ECC 估计平移校正，输出有效区 | 与二共用服务，另有 2 个入口 | 给出对齐、错位、未知或拒绝。部分有效的配准产物在单块检测前停止。 |
| 四　影像修复 | 直方图匹配，非局部均值、双边、中值和高斯去噪，反锐化掩模锐化 | `preprocess`，3 | 曝光异常分支实际匹配亮度，对派生图重新检查质量与对齐。 |
| 五　变化检测 | 建筑链路固定 TinyCD。原六种模型另含 BIT、ChangeFormer、SNUNet、DDPM-CD、MCI | 原六个服务共 7 个入口，MCI 还提供描述 | 当前跨数据集任务实际调用 `scene_tinycd` 的 `detect_building_change`。团队扩充的 18 个服务覆盖光学、语义、时序、SAR、点云等任务。它们与原接口存在后端重合，例如 TinyCD。 |
| 六　结果复核 | 连通域、GDAL sieve、去小斑块、填洞，同模型翻转与概率证据 | `change_review`，2 | 复核原 mask，明确授权才采用候选，记录所选文件与 SHA-256。补证不足可标出待人工确认区域。 |
| 七　统计与解释 | 有效区内计数、占比、区域数量、面积、空间导出，生成 Markdown 和 JSON | `change_statistics`，2 | 此次交付使用变化像素、有效像素和八邻域区域数。离线验收独立读取所选 mask 重算，按至少 6 像素保留区域。 |

完整配置实际执行 MCP `tools/list`，得到 **29 个服务、41 个唯一工具名，发现错误 0 个**。其中场景 C 注册表是 11 个服务、21 个入口，扩展库是 18 个服务、20 个入口。场景 C 集成配置给原 TinyCD 服务使用 `scene_tinycd` 这个 ID。六个服务可以跑这次单检测器链路，二、三共用一个服务。服务数、入口数和独立模型数分别计数。逐入口名称与两类实跑样本见[验收证据](evidence.json)。

## 跨数据集测试怎么读

模块五使用现有 `levir_best.pth` 权重。每个用例启动真实 Lagent，通过 MCP 调用独立算法进程。DeepSeek 从自然语言提取授权，运行时按工具结果限定下一步及实际文件参数。跨数据集的每例使用同一条请求，只有双期 RGB 文件作为业务输入。请求允许必要的平移配准，要求质量告警转人工，保留初始预测。每个用例都由工具实测对齐状态，没有向模型提供人工标签、预期变化数量或独立的“已经对齐”声明。

**固定样本**使用两个新数据集测试分片的前四对影像。按不重叠的 256×256 网格在每对影像中各取标注变化最少和最多的一块，同值按扫描顺序取首、尾。另各送入第一对的原尺寸影像，并以 LEVIR-CD 的既有样例做对照。共 8 对新影像、16 个新图块、2 个原尺寸用例和 1 个旧样例。这个设计用于覆盖有变化和少变化的输入，原图和从中裁出的图块有关联。

**演示样本**从另一批测试行（从 0 计数的第 4 至 35 行）顺序查找。对仍缺少的正例或背景例执行现有质量与配准检查，择取首个通过的图块，随后由 Agent 从原始 RGB 重新运行整条链路。两组样本均按同一坐标裁剪三幅原始 PNG；无插值或填充。挑选时没有查看 TinyCD 预测。演示集的交付率只反映已经筛选的输入。

S2Looking 提供侧视卫星双期影像；本次取实际测试分片中的 1024×1024 RGB 与单通道合并变化标注。[项目仓库](https://github.com/S2Looking/Dataset) · [固定数据版本](https://huggingface.co/datasets/EVER-Z/torchange_s2looking/tree/9b28e79ed7629248ec164883e77365e1f30e517b)

FOTBCD-Binary 来自法国 IGN 正射影像和建筑地形数据，本次源图为 512×512。两组参考标签均在解码后检查只有 0 和 255，TinyCD 的预测标签检查为 0 或 1。[项目仓库](https://github.com/abdelpy/FOTBCD-datasets) · [固定数据版本](https://huggingface.co/datasets/abdevd/FOTBCD-Binary/tree/7ebaa487d49215fdc684461ee52b41adafd83e86)

## 结果与修复

| 固定用例 | 输入数 | 转人工的实际原因 | 自动报告 |
|---|---:|---|---:|
| S2Looking | 9 | 质量告警 7，对齐未知 1，原尺寸超限 1 | 0 |
| FOTBCD-Binary | 9 | 质量告警 2，对齐未知 6，原尺寸超限 1 | 0 |
| LEVIR-CD 对照 | 1 | 对齐未知 1。本次没有提供前次受控回归中使用的独立对齐声明 | 0 |

19 条停止轨迹均由离线审计核对；每条都记录了触发停止的工具结果，并在下游检测前结束。两张原图的尺寸分别是 1024×1024 和 512×512。质量标签中常见的是相对梯度较低等筛查线索，是否需要修复仍取决于具体时相与原图内容。

演示筛选在 S2Looking 中实查 249 个窗口，得到一个有标注变化的图块和一个背景图块。在 FOTBCD-Binary 中实查 126 个窗口，得到一个有标注变化的图块。三个样本分别完成网格、质量、对齐、TinyCD、复核、统计报告六次真实 MCP 调用。影像修复是有条件的分支，另由原有曝光异常用例验证。

| 演示图块 | 标注变化像素 | 预测变化像素 | 预测区域数 | 前景 IoU | 前景 F1 |
|---|---:|---:|---:|---:|---:|
| S2Looking，1596.png | 3,354 | 1,873 | 2 | 0.429 | 0.600 |
| S2Looking，4820.png | 0 | 0 | 0 | 无前景 | 无前景 |
| FOTBCD-Binary，116 | 10,630 | 0 | 0 | 0 | 0 |

S2Looking 正例的预测与标注重合 1,569 个像素，另有误报 304 个、漏检 1,785 个。FOTBCD 正例中，模块七正确统计了模块五的空预测；人工标注揭示整块漏检。线下审计读取标注，线上运行没有取得这份独立证据。单个图块的得分只解释该次预测。

本轮复现并修复了三个影响现场验收的问题。

1. 必需 MCP 工具没有出现在发现结果中时，原执行器继续索要同一动作，最后可能只报告预算或格式错误。现在会给出缺失工具名并结束。在真实 CLI 中刻意不加载模块一，第一次请求 `grid_inspect` 即停止，成功工具调用为 0。
2. 人工交接原先只说“存在质量告警”或“尺寸不满足”。现在回复含触发的具体告警、对应时相，或两期实际尺寸、单块所需尺寸和模块一的准备步骤。
3. 两次预测都为零，却分别对应真背景和漏检。模块七和 Agent 现在在受复核的建筑空预测上说明数值来自所选掩膜，并给出核查漏检所需的独立证据。审计同时检查 JSON、Markdown 和回复。

本轮另外通过 29 项 Agent 单元测试、14 条受控决策与真实 MCP 的模块交接回归、18 条原有真实模型分支回归。调整零预测解释后，零变化、曝光修复、采用候选和补证转人工又重复通过 4/4。数据集演示最终版的三张掩膜也分别用另一套混淆矩阵实现核对了 TP、FP 和 FN。

**后续验收的缺口。** 优先请队友在第二台机器从配置导出开始复跑一次，让路径、权重及依赖方面的问题可见。若后续要求能直接处理整景或达到业务精度，需要再验收两项能力：把模块一的切块和回填接入逐块质量检查、配准、复核的默认编排，记录有效和未处理的范围；用独立、带人工判断的区域评估质量门槛的误拒与漏放，并在独立测试分割上评估建筑漏检。在固定样本之外校准阈值时应保留未参与调参的测试集。

## 复跑

在集成仓库根目录打开 PowerShell。Agent 使用已有运行环境和团队服务配置。准备样本的 Python 环境需要 Python 3.11 或更高版本、Pillow、NumPy 和 PyArrow。独立审计使用 SciPy。重做演示筛选还需要 OpenCV，与本机配准工具一致的版本是 4.10.0。

```powershell
$py = '.\agent_runtime\.venv\Scripts\python.exe'
$cfg = 'outputs/mcp-local/services.json'
# 换电脑时，先根据本机注册表导出文件生成配置，并按模块文档准备权重与运行环境
# & $py scripts/configure_scene_agent.py <本机注册表导出文件> $cfg
& $py scripts/run_mcp_agent.py --config $cfg --list-tools
New-Item -ItemType Directory -Force RS-Dataset/cross-set | Out-Null
curl.exe -fL --retry 2 -o RS-Dataset/cross-set/s2looking.parquet 'https://huggingface.co/datasets/EVER-Z/torchange_s2looking/resolve/9b28e79ed7629248ec164883e77365e1f30e517b/data/test-00000-of-00005.parquet?download=true'
curl.exe -fL --retry 2 -o RS-Dataset/cross-set/fotbcd.parquet 'https://huggingface.co/datasets/abdevd/FOTBCD-Binary/resolve/7ebaa487d49215fdc684461ee52b41adafd83e86/data/test-00000-of-00002.parquet?download=true'
python scripts/building_dataset_fixtures.py
python scripts/building_dataset_fixtures.py --demo
$env:DEEPSEEK_API_KEY = [Environment]::GetEnvironmentVariable('DEEPSEEK_API_KEY','User')
& $py scripts/validate_building_datasets.py --config $cfg
& $py scripts/validate_building_datasets.py --config $cfg --fixtures outputs/mcp-dataset-demo-fixtures
```

两次运行各输出一个目录。第一个目录执行 `python scripts/audit_building_datasets.py <运行目录>`。第二个目录执行相同命令并指定 `--fixtures outputs/mcp-dataset-demo-fixtures`。审计逐例核对调用、实际文件和结束条件，并只对已交付 mask 计算前景 IoU 和 F1。预测和标注都无前景时，指标记为空值。报告文件路径见每个用例的 `agent_result.json` 中的 `verified_report`。公开证据包含输入哈希、像素计数、窗坐标和模型结果摘要；原始遥感数据保存在本机。

### 现场只跑一例

完成样本准备后，以下命令演示 S2Looking 的有变化图块。打开终端返回的 Markdown 和 JSON，可当场核对 1,873 个预测变化像素、2 片区域以及本次复核的文件指纹。

另以默认路由测试了自然语言原话“帮我复核这两张图里的建筑变化，占多少、分几片？给我一份可以打开的统计报告。”这次省略了指定建筑流程和强制报告的两个标志。Agent 同样实际调用六个工具，返回 2.86%、2 片以及两份报告的路径。

```powershell
$tile = 'outputs/mcp-dataset-demo-fixtures/000'
& $py scripts/run_mcp_agent.py --config $cfg --services pair_grid,quality_registration,preprocess,scene_tinycd,change_review,change_statistics --require-building-review --require-report --max-calls 14 --max-turns 18 --image-before "$tile/A.png" --image-after "$tile/B.png" --question '请复核这两期影像的建筑变化。按原始预测报告变化占比和区域数，质量或对齐证据不足时转人工。'
```
