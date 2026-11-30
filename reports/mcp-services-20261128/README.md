# MCP 服务验证记录（2026-11-28）

已完成 TinyCD 建筑变化和 MCI 道路变化两个 stdio MCP 服务的实际搭建、独立环境安装和推理验证。汇总证据为 `summary.json`，使用说明在 `docs/mcp-services.md`。

## 已通过的检查

- 12 项检查全部通过：10 项输入/输出/类别映射/CPU 位置嵌入等单元检查，以及 2 项真实子进程 stdio 检查。
- CPU、GPU 分别启动两个服务，完成 initialize、tools/list、读取能力资源、tools/call 和 ping。
- 共 28 次无效输入检查均返回 `isError=true`，包括文件缺失、灰度、错误尺寸、损坏文件和缺少必填参数。
- 共 8 次真实模型推理成功：每个服务在 CPU、GPU 各连续调用两次。输出为单通道 0/1 Mask、独立彩色预览及 JSON 记录。连续调用的 run_id 和文件路径不同，第二次复用已加载模型，原图哈希未变。
- 官方 MCP Inspector 2.17.0 分别发现了两个工具，各服务仅提供一个推理工具。
- 两个 `.venv` 的 prefix 分别属于对应算法，系统 site-packages 未继承，用户 site-packages 未启用。共用 uv 缓存，环境独立。
- `RS-Weight` 的两份集中权重与原位置是同一文件的硬链接，原文件保留。
- 项目级 `.codex/config.toml` 已写入并能被 TOML 解析。当前对话没有热加载新工具的证据，需要在客户端重载后确认。

## 样例数值对照

对照输入为现有 `Multi_change/demo_images/A.png`、`B.png`，大小 256×256。原实现运行于旧 Conda Python 3.9 环境，新服务运行于独立 uv Python 3.11 环境。原输入哈希和原结果保存在 `parity/original_reference.json` 等记录中。

- TinyCD：新 GPU Mask 与原 GPU Mask 差异 0 像素；新 CPU Mask 与原 CPU Mask 差异 0 像素。
- TinyCD 的原 CPU 与原 GPU 结果本身相差 3/65,536 像素。当前样例 CPU 前景 21,366 像素，GPU 前景 21,365 像素。
- MCI：新 GPU 道路 Mask 与原 GPU 道路 Mask 差异 0 像素，三类 argmax 也一致；原始 logits 未逐位一致，最大绝对差约 0.00417。
- MCI：新 CPU 道路 Mask 与原 GPU 道路 Mask 相差 1/65,536 像素；三类 argmax 相差 1 像素。logits 最大绝对差约 0.01122、平均绝对差约 0.001353。
- MCI 原实现不直接支持 CPU；此项属于新增 CPU 路径与原 CUDA 路径的跨设备比较。报告保留差异，不把它标为严格数值等价，也不通过放宽阈值隐藏差异。

Mask 一致性是此样例上的兼容性证据；不是准确率，也不能推出所有输入均等价。MCI 道路精度尚需道路标注数据的独立评估。CPU 与 GPU 输出允许在实际评测中分别记录，优先沿用已验证 GPU 路径开展论文对照实验。

## 证据文件

- `cpu_protocol.json`、`gpu_protocol.json`：最终实际调用、工具模式、能力说明、错误通道、Mask 检查和原图不变性。
- `inspector_tinycd.json`、`inspector_mci_road.json`：Inspector 的工具发现结果。
- `summary.json`：环境、协议、权重硬链接及数值对比汇总。
- `parity/`：原输出、新输出与对应 JSON；`original_mci_logits.npy` 为原 logits 对照。
- `unit_and_protocol_tests.log`：本机检查日志，受现有 `*.log` 忽略规则影响，不默认提交。
- `initial_attempt/`：首次部署缺少旧 torch 所需的 `pkg_resources` 时的历史失败记录；补上锁定的 setuptools 后，最终报告已通过。

模型加载、权重哈希和结果写入都计入工具耗时，末尾 JSON 记录写入不计入。报告区分首次加载和缓存命中，不把这些数据冒充纯网络 forward 基准。

## 本次未验收的能力

本次没有训练模型、重新测全数据集精度、运行 DeepSeek 自主工具选择、对比固定流程，或验证跨数据集泛化。原 DeepSeek/Lagent 入口没有自动换成 MCP。只读能力问答文件是后续 LLM 评测候选，不是已完成的 LLM 评测结果。
