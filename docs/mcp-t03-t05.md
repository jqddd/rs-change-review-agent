# T03、T04、T05 工具

三个服务均已实际安装独立 uv 环境、取得对应官方任务权重，并完成 CPU/GPU 后端推理和 MCP 协议调用。它们增加的是不同任务能力，不是三个可以任意互换的建筑检测器。当前结果属于接入及样例验证，不等于完成独立场景精度验收。

## T03：混合地物二值变化

- 工具：`rs_changeformer_detect_mixed_changes`。
- 服务：`mcp_services/changeformer_dsifn/server.py`。
- 模型：ChangeFormerV6，官方 DSIFN 专用 checkpoint，373 个模型状态张量全部严格匹配。
- 输入：已对齐 RGB PNG/JPEG，原生 256×256。
- 输出：`0=非变化、1=DSIFN 标注定义内的变化`；不能从二值图直接读出“树变成建筑”。
- 默认样例：`RS-Dataset/mcp-smoke/t03/A.png`、`B.png`，来自作者 `samples_DSIFN/0_2.png`，原生 256，并有标签和作者预测可作诊断。
- 权重：`RS-Weight/changeformer_dsifn/best_ckpt.pt`，必须是 DSIFN 权重，不是原有 LEVIR 权重。

CPU 样例预测与作者公开预测一致；GPU 相差 1 像素。该单个 demo 的 IoU 约 0.5062、F1 约 0.6722，只是诊断。源码来源、预处理对照及上游使用条件见该服务的 `README.md`。

Windows 下曾发现 stdio 开始通信后才导入 SciPy 的 C 扩展会等待。服务入口现在主线程预导入 `scipy.io`，模型及权重仍在首次推理时加载；真实 MCP CPU/GPU 均验证通过。

## T04：语义地类转换

- 工具：`rs_mambascd_detect_semantic_changes`。
- 服务：`mcp_services/mambascd_second/server.py`。
- 模型：MambaSCD-Tiny，官方 SECOND 权重。按作者官方兼容映射转换 590 个名称后，802 个模型状态张量全部严格加载，无缺失、额外或尺寸错误。
- 输入：已对齐 RGB PNG/JPEG，原生 **512×512**。256 图不能直接调用，不做自动放大。
- 默认样例：`RS-Dataset/mcp-smoke/t04`，为原生 512 的**合成功能样例，无真实 SECOND 标签**。
- 权重：`RS-Weight/mambascd_second/MambaSCD_Tiny_SECOND_SeK_0.2208.pth`。

保留原网络和官方 PyTorch CrossScan/CrossMerge。针对 Windows 缺少原生 selective_scan 编译算子，提供独立的纯 PyTorch 仿射前缀扫描计算后端，在 CPU 和 CUDA 张量上执行。它不是官方原生 CUDA 扩展；已与官方 `selective_scan_ref` 做短序列、长序列、接近 1 衰减和分块边界的数值对照，但未声称整模型与官方原生 CUDA 逐值等价。CPU/GPU 完整 512 推理均已成功。

原模型语义 head 有 **7 个输出通道**，不是把六类结果统一加一：

- 0：背景或未指派。
- 1：低矮植被。
- 2：非植被地面。
- 3：树木。
- 4：水体。
- 5：建筑。
- 6：运动场。

除通用文件外，还返回：

- `semantic_before.png`：T1 语义，仅保留预测变化区域。
- `semantic_after.png`：T2 语义，仅保留预测变化区域。
- `transition_label.png`：单通道 uint16，非零编码为 `T1类别*256+T2类别`。
- `diagnostics.transitions`：有前后类别的变化像素转换统计。
- `semantic_unassigned_changed_pixels`：二值变化为 1、但至少一期语义为 0 的像素数；这些像素不伪造转换。
- `same_class_changed_pixels`：两期有类别且类别相同、二值分支仍预测变化的像素数；不强行改成未变化。

转换图 0 表示没有可报告的赋类转换，可能是未变化，也可能是变化像素语义未指派，需要结合二值 Mask 区分。语义图是变化区域类别估计，不能当作完整场景真实地类图，也不能扩展为作物种类或毁损等级。

## T05：森林覆盖变化/损失候选

- 工具：`rs_forestchat_detect_forest_changes`。
- 服务：`mcp_services/forest_change/server.py`；数值适配：`algorithms/forest_change/inference.py`。
- 模型：Forest-Chat FC-Supervised 的 Forest-Change 专用权重，使用该任务的两类 head 和专用归一化。
- 输入：已对齐 RGB PNG/JPEG，256×256。
- 输出：二值森林覆盖变化 Mask；源数据主要为热带/亚热带森林损失，不宣称恢复、树种、原因或亚米级单木能力。
- 权重：`RS-Weight/forest_change/Forest-Change_model.pth`。
- 样例：`RS-Dataset/mcp-smoke/t05`，来自作者真实森林影像，原图 480×480 保留，预处理与离线 256 PNG 准备过程有记录；MCP 不自动缩放。

encoder/neck/decoder 的 176/966/52 项状态张量全部匹配，本 checkpoint 没有额外 neck 张量被忽略。检测不需要词表；作者未发布词索引映射，因此没有开放描述生成，也没有编造词表。

真实样例 CPU/GPU Mask 一致，但仍有误检和漏检。公开 33 对数据的离线 PNG 诊断：前景 IoU 约 0.3687、F1 约 0.5388，mIoU 约 0.6648；同图负对照仍有 5 个误报像素。离线 uint8 缩放与作者 float32 缩放存在量化差异，不能称论文指标复现，更不是独立林区泛化结论。

## 调用和环境

三个工具参数仍是 `image_before`、`image_after`、`output_dir`，均为绝对本机路径。设置 `RS_DEVICE=cpu/cuda/auto` 选择设备；配置已登记到项目 `.codex/config.toml` 及两个客户端示例文件。重载客户端后才能在应用中看到新工具；原 DeepSeek 聊天入口尚未切换为 MCP。

在项目根目录的 PowerShell，可直接验证某一个工具：

```powershell
.\work\mcp-tooling\bin\uv.exe --directory .\mcp_services\tinycd run --frozen --no-sync python ..\..\scripts\validate_mcp_services.py --server changeformer_dsifn --device cuda --repeat 2
```

把 `--server` 改成 `mambascd_second` 或 `forest_change` 即可；客户端会使用各任务对应默认样例，各模型仍由自身 uv 环境运行。`--device cpu` 可验证 CPU，`--skip-inference` 只验证协议和错误参数。用自己的数据时加 `--fixture-dir`，目录中放原生正确尺寸的 `A.png`、`B.png`。不同尺寸任务不要共用一个输入目录。

环境复建使用 `scripts/setup_mcp_services.ps1 -Service <服务名>`。脚本只安装独立环境，不自动重新下载全部权重和数据。权重/源码来源见三个算法或服务 README；锁文件必须保留。三份权重都已固定 SHA256，错误任务权重会被拒绝。

T03/T05 官方 checkpoint 含优化器等旧训练元数据，旧 torch 的 `weights_only` 无法直接读取；适配器只在**完整文件 SHA256 等于已核实官方文件**后读取，随后只使用并严格检查模型状态，不继续训练。T04 裸状态字典使用 `weights_only=True`。

接下来的场景验收需要真实且有标签的 DSIFN/SECOND/Forest-Change 数据与独立地域，分别评价二值变化、语义/转换和森林损失，冻结输入口径与阈值。只有完成这些，才适合评价 Agent 如何选工具以及相对固定流程的收益。
