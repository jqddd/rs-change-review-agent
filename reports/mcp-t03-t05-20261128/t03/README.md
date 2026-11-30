# T03 接入记录

配置为 ChangeFormerV6－DSIFN，不使用现有 LEVIR 建筑任务权重。

本次完成独立 uv 环境、推理适配、stdio MCP 服务与真实 checkpoint CPU/GPU 推理。4 项模型契约检查通过。网络 373 个当前张量严格加载，原 demo 预处理逐值相同。

`cpu_checkpoint_smoke.json`、`cuda_checkpoint_smoke.json` 保存真实模型证据。原生公开 demo `0_2.png` 中 CPU 结果与作者附带预测完全一致，GPU 相差 1 像素；CPU/GPU 也相差 1 像素。变化类 IoU≈0.5062、F1≈0.6722，仅为该公开样例诊断，不是独立数据集精度。

`stdio_cpu_smoke.json` 保存真正 MCP 客户端的工具发现、错误通道、只读能力资源和一次 CPU 推理。`weight_download.json` 记录官方 ZIP 成员、大小、SHA256 与 CRC32；`source_audit.json` 记录与作者固定提交的 7 个源文件核对。

首次 stdio 推理曾在 Windows 的 SciPy `_iterative` 编译扩展延迟导入处阻塞。通过服务主线程预导入 `scipy.io` 解决，未改算法计算。最终 `stdio_cpu_smoke.json` 是修复后真实成功记录。

输入样例位置为 `RS-Dataset/mcp-smoke/t03/{A,B,label}.png`。样例来自已有公开 ChangeFormer demo，原生256×256，无额外预处理/缩放。未扩展为全 DSIFN 测试或跨地域验证。

使用说明、权重获取和边界见 `mcp_services/changeformer_dsifn/README.md`。
