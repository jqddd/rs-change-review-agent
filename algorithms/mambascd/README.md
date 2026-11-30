# MambaSCD-Tiny / SECOND（T04）

本目录包含作者 ChangeMamba 的锁定网络源码与原生 Windows 的推理计算后端移植。MCP 入口位于 `mcp_services/mambascd_second`，依赖由该目录自己的 uv 环境管理。

## 来源与权重

- 上游：https://github.com/ChenHongruixuan/ChangeMamba
- 锁定提交：`9ce9cec13f9ea14bc0ad91f071577ec9b3a97983`，逐文件 SHA256 见 `source_manifest.json`。
- 上游 Apache-2.0 许可证保留在 `upstream/LICENSE`。
- 官方完整任务权重：https://zenodo.org/records/15479555/files/MambaSCD_Tiny_SECOND_SeK_0.2208.pth?download=1
- 作者另提供 Google Drive：https://drive.google.com/file/d/1Q2hMC320vCpp5MQA8SK54iFY7L5JF9qN/view
- 文件大小：148,843,974 bytes；MD5：`d1c1d50267da8063b9caa56b63ff1396`。
- 本机下载 SHA256：`836065516ceef09689fd3180d7aba8b8777523cb9c41b4e7ff982551d989ee4a`。
- 放置位置：项目 `RS-Weight/mambascd_second/MambaSCD_Tiny_SECOND_SeK_0.2208.pth`。不将大型权重提交到 Git。

此任务权重含 802 个裸 state_dict 项。官方 2026 年重构调整了 decoder 的参数名称，因此调用作者 `changedetection/checkpoints.py` 的 legacy 映射逻辑，再严格校验名称、形状并 `strict=True` 加载。实际 802/802 项全部加载，590 项名称重映射，缺失/额外/形状不符均为零；不使用随机初始化残留权重凑合运行，也不使用 encoder-only ImageNet 权重代替完整任务权重。

## 原生 Windows 的 selective scan

官方只承诺 Linux 环境，原实现依赖 Triton 与编译的 selective_scan CUDA 算子。本接入保留官方网络和 PyTorch CrossScan/CrossMerge 的数值实现，固定 `vssm_tiny_224_0229flex` 配置（`forward_type=v3noz`、`d_state=1`），以 `portable_scan.py` 代替其 selective scan 计算后端。

移植计算相同的状态递推：

```
x[t] = exp(delta[t] * A) * x[t-1] + delta[t] * B[t] * u[t]
y[t] = sum(C[t] * x[t]) + D * u[t]
```

实现为每块 256 步的仿射前缀组合，不采用会在长序列中下溢的“累积乘积再相除”方式。它执行真实模型计算，未安装假的 CUDA 扩展。加载源码时仅在 AST 层移除未使用的 Triton import；若误选 Triton forward 分支则明确报错。

对照使用保留在 `reference/selective_scan_interface.py` 的 state-spaces/mamba 官方 `selective_scan_ref`；其许可证保留为 `reference/MAMBA_LICENSE`。专用检查覆盖分组短序列、非二次幂长度、不等分块、4099 步接近 1 的衰减、多状态强衰减、语义 ID 不偏移、不支持的6类head拒绝、错误任务权重提前拒绝，以及归一化与作者函数逐值对照。数学核 CPU 对照最大误差为约 `1.97e-6`。这项核对不能替代“整模型与原生 Linux CUDA 在同一真实样例上的输出等价验证”，后者本次未完成。

## 输入与输出含义

- 输入必须是已配准原生 RGB 512×512 PNG/JPEG；接口不会静默缩放或转换通道。
- 预处理顺序与作者一致：先把 0–255 RGB 转为 float32，各通道减 `[123.675,116.28,103.53]` 后除 `[58.395,57.12,57.375]`，再转 CHW。官方函数的固定源码保留为 `reference/imutils.py`，以逐值测试避免先用float64运算再转float32的舍入差异。
- 二值输出通过 2 类变化 head argmax 得到，不输出变化成因。
- 两期语义 head 是 **7 类**，不是6类再加1。原ID：0=背景/未指派，1=低矮植被，2=非植被地表，3=树木，4=水体，5=建筑，6=运动场。
- 官方语义训练将 GT 0 映射为255，并在 CE/Lovasz 中 ignore；因此不将未变化区域解释为完整场景地类图。
- 按官方推理，分别对两期语义 argmax 后乘二值变化 Mask，未变化区域为0。若二值判为变化但语义 head 仍预测0，则保留未指派，不能强行补成某种地物。
- 转换统计只使用二值变化且两期都已赋类的像素。同类变化应单列，不能捏造为不同地类转换。

## 验证边界

实际独立环境已在 CPU / RTX4060 Laptop GPU 上完成原生512全模型推理。GPU 合成样例一次 forward 约2.58秒，峰值 allocated 约1.04GiB；该耗时不等于官方 CUDA 内核速度。

`RS-Dataset/mcp-smoke/t04` 中的 A/B 是原生512的程序生成样例，元数据明确标注 synthetic、无GT。它只证明加载、执行和输出契约可用，不能证明 SECOND 场景精度或泛化。真实 SECOND、独立地域与稀有转换效果仍需按任务验证标准测量。

对应记录在 `reports/mcp-t03-t05-20261128/t04`。推理服务只暴露推理，不提供训练或测试工具。
