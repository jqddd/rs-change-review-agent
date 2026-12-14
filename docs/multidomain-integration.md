# 第二、三、四批工具接入记录（2026-12-05）

本轮新增10个工具接口，其中8个完成真实 MCP 推理/计算，2个仍被明确阻塞。新增工具也已接入项目原有 Lagent/ReAct 框架，完成脚本选择的链路检查和真实 DeepSeek 的任务选择检查。没有开展训练、微调或独立测试集精度评估。

## 分批结果

第二批增加3个固定权重候选，复用一个 BiFA 实现：

- `rs_bifa_sysu_detect_changes`：SYSU-CD 权重，RGB256×256，混合地物二值变化。
- `rs_bifa_dsifn_detect_changes`：DSIFN-CD 权重，RGB512×512，混合地物二值变化。
- `rs_bifa_clcd_detect_changes`：CLCD 权重，RGB512×512，耕地变化候选；不输出转换前后地类。

三组权重均与官方 Git blob 校验一致。公开检查点各有835个张量，当前官方推理模型有381个张量；全部381个当前张量严格匹配、加载。另454个旧张量与官方演示的 `strict=False` 行为一致，采用精确允许清单记录，未来有未知多余、缺失或形状不一致时拒绝加载。修改只涉及完整任务权重下取消 ImageNet 初始化、初始化专用依赖、设备绑定和未参与 BiFA forward 的 SegFormer head 保留。未把这种检查写成原始训练图或论文指标复现。原有 ChangeFormer-DSIFN 保留；MambaBCD 等进一步备用模型尚未新增。

第三批增加或准备不同任务域候选：

- `rs_worldfloods_compare_optical_water`：WorldFloodsV2 BGRI UNet，学习型光学水体/云提取；两期输出相减得到新增水体候选。严格要求 S2 L1C 物理反射率和明确的 B02/B03/B04/B08 顺序。新增水体不自动等于洪水。
- `rs_floodvit_detect_sar_floods`：KuroSiwo FloodViT，三时相224×224 GRD VV/VH。输出非水体、永久水体、洪水候选。完整对象检查点已经过 SHA256 固定、受限反序列化和张量导出；280个张量全部严格加载。重建图与官方原对象在固定随机输入上的 logits 最大绝对误差为0。
- `rs_prithvi_segment_burn_scars`：Prithvi EO2 300M + UNet，单期 HLS 六波段火烧迹地分割，512×512。355个模型张量严格加载，使用作者公开的真实 HLS 示例完成 MCP 推理。不是双期新增火烧判断或火烧严重度评估。
- `rs_landslide4sense_segment_landslides`：官方单期14通道 U-Net 和 HDF5 契约已准备；官方 IARAI Nextcloud 链接多次发生 TLS 失败，且用户没有本地权重，**未完成真实推理**。不把它当作已可运行的工具。
- `rs_changemamba_bright_assess_damage`：官方 BRIGHT 权重已下载和固定哈希，但建筑解码器最浅阶段的检查点为卷积/BN，已核对的2025、2026公开代码为 VSS 模块，严格加载失败。**未完成推理，不用猜测的网络结构代替**。保留兼容性证据并标记不可用。

森林任务继续使用已经接入的 Forest-Chat / Forest-Change 后端。LEVIR-MCI-Trees 等候选的像素标签与任务权重对应关系尚未充分核实，没有新增一个名称相似却语义不清的“森林模型”。原 BBUnet、ChangeOS、dNBR 和 SAR 洪水规则工具继续保留。WorldFloods 是本轮选用的光学水体候选，没有另外重复接入 Prithvi-Sen1Floods11。

第四批增加2个不需要权重的经典对照：

- `rs_irmad_detect_spectral_changes`：IR-MAD，迭代重加权 CCA，输入同传感器、同网格、匹配顺序的2..32个光学反射率波段及质量掩膜。输出 MAD 分量、卡方统计量、未变化模型尾概率、二值候选和有效区。尾概率不是标定置信度，也不提供建筑/森林等语义。
- `rs_c2c_compare_pointclouds`：精确 T2→T1 最近邻点云距离，使用 SciPy cKDTree，无符号、米制。作为低成本几何对照，输出逐点距离与阈值候选；不提供 M3C2 显著性、带符号位移、体积或毁损等级。

原 S-CCD、COLD、CVA、M3C2 等经典/时序后端继续复用；真实遥感时序、点云场景精度仍需另行验证。

## MCP 与 Agent 组织

新增两个独立环境/服务：

- `multidomain`：9个具名工具，其中7个可运行、2个阻塞。它们共享兼容的 Torch2.1 CUDA 环境，算法代码仍分别位于 `algorithms/<algorithm>/`。模型在调用时加载。
- `prithvi_burn`：1个工具，单独的 Torch2.6 CPU / TerraTorch0.99.8 环境，避免改动已有训练/推理环境。

一个服务可以暴露多个工具，不要求一个模型单独启动一个服务。Agent 发现阶段按 `tool_name` 匹配该工具自己的能力画像，避免将同服务的其他画像混入。`available_for_inference=false` 或 `blocked_*` 会被执行器拦截，不会因为 LLM 错选就启动已知不可用模型。原 Lagent ReAct、MCP 传输、文件证据检查和调用预算均继续使用。

当前配置共有22个服务、预计32个工具，其中包含本轮2个不可运行候选。这是配置数量；本轮只重新验收新增2个服务的10个接口，不代表全部旧工具都重新做过测试。

Windows 实测中 SciPy 的部分本机扩展在 MCP stdio 线程启动后首次导入会挂起。两个新服务提前在主线程初始化数学库并限制线程数，修复后 IR-MAD、C2C、Prithvi 均能返回。这个步骤不加载神经模型。Prithvi 关闭第三方更新检查，将图形缓存写入项目临时目录，并禁止额外基础权重联网下载。

## 本轮验证证据及边界

- 算法/契约单元检查11项、Agent 回归16项通过。覆盖仿射辐射变化不变性、植入光谱变化、退化协方差拒绝、C2C 暴力距离对照、点身份、输入模态拒绝、已知不可用工具禁止执行等。
- 8个可用候选均有真实 MCP 成功记录和实际输出文件；2个阻塞候选有明确错误记录，未计入成功推理数。
- 对8份成功输出检查标签取值、像素计数、NoData/有效区、网格坐标、光学新增水体逻辑或点云暴力距离对照。
- 原 Lagent + 脚本选择：耕地、SAR 洪水、点云3条链路通过；它证明执行与结果回传，不证明智能选择。
- 原 Lagent + 真实 DeepSeek：3条任务/域选择成功调用，以及1条 BRIGHT 不可用候选说明，共4条通过。它证明本次输入条件下的选择行为，不证明通用择优或精度收益。
- 除 Prithvi 的作者真实 HLS 示例外，新增工具采用明确标记的合成契约样例。作者示例也没有独立真值，本轮不能计算可信的跨数据集 IoU/F1，更不能声称补充模型已解决泛化问题。

汇总和逐次记录位于 `reports/multidomain-integration-20261205/`，算法来源在 `algorithms/multidomain_sources.json`；权重在忽略提交的 `RS-Weight/`，没有上传到 GitHub。

## 本机使用

在项目根目录的 CMD 中逐条执行：

```bat
powershell -File scripts/setup_mcp_services.ps1 -Service multidomain
powershell -File scripts/setup_mcp_services.ps1 -Service prithvi_burn
agent_runtime\.venv\Scripts\python.exe scripts\download_multidomain_weights.py
mcp_services\multidomain\.venv\Scripts\python.exe scripts\prepare_floodvit_checkpoint.py
agent_runtime\.venv\Scripts\python.exe scripts\run_mcp_agent.py --services multidomain,prithvi_burn --list-tools
```

本机已经安装并验证过，不需要现在重复安装。其他机器下载时可显式给下载脚本传 `--proxy http://主机:端口`。只有受限旧 FloodViT 对象转换步骤读取完整 Python 模型；实际工具只读取固定哈希的张量检查点。BRIGHT 权重下载默认跳过，因为它尚不可用。

创建明确标记的合成样例：

```bat
mcp_services\multidomain\.venv\Scripts\python.exe scripts\prepare_multidomain_fixtures.py
agent_runtime\.venv\Scripts\python.exe scripts\validate_multidomain_tools.py --device auto
agent_runtime\.venv\Scripts\python.exe scripts\validate_multidomain_agent.py
agent_runtime\.venv\Scripts\python.exe scripts\validate_multidomain_agent.py --live
```

若要加入作者真实 HLS 示例，先从 Prithvi 模型库下载文档引用的示例文件，再给样例脚本传 `--hls-example 绝对路径`。真实 Agent 使用已保存或环境变量中的 DeepSeek Key，不在代码和命令行中写 Key。

真实数据使用需要按对应工具契约提供清单，不能把这里的合成清单直接当作可用的遥感数据产品。下一阶段应补独立真值数据和统一场景评估，再决定候选默认次序、复核条件及计算预算。

## 尚未完成及许可

Landslide4Sense 需要取得官方检查点并通过完整严格加载/真实前向验证；BRIGHT 需要取得与权重匹配、可核验的作者计算图，不能只调成 `strict=False`。森林新域、更多备选以及跨数据集精度评估仍是后续工作。

WorldFloods 权重/数据为 CC-BY-NC-4.0，源代码 LGPL-3.0；KuroSiwo 和 Landslide4Sense 源代码 MIT，相关数据/权重须同时遵循作者说明；Prithvi 模型 Apache-2.0。BiFA 检查树未提供明确的仓库根许可证，文件包含 NVIDIA 源码许可头，外部分发前需澄清许可。原始声明和已获取的许可证保存在 vendor 目录，没有在本轮提交、推送或发布。
