# Prithvi BurnScars MCP

使用官方 Prithvi EO2 300M + UNetDecoder 火烧分割任务权重。独立 Python3.11、Torch2.6 CPU、TerraTorch0.99.8 环境；不修改原 Torch2.1 CUDA 环境。

工具：`rs_prithvi_segment_burn_scars`。单期 HLS S30/L30、512×512、六个明确排序的反射率波段与质量掩膜。返回0/1/255火烧迹地候选和有效区 GeoTIFF，保留原坐标。单期分割不能确定新增火灾日期，也不输出火烧严重程度。

安装：`powershell -File scripts/setup_mcp_services.ps1 -Service prithvi_burn`。

权重：`python scripts/download_multidomain_weights.py --models prithvi_burn`。

Agent 选择该服务时使用 `--device cpu` 或 `auto`。若显式请求 CUDA，本 CPU 环境会报错，不会悄悄换设备。加载完整任务权重时关闭额外基础模型下载；模型参数和形状全部严格加载。

已用模型作者公开的真实 HLS 示例完成前向调用；这不等于独立测试集精度验证。详细证据见 `reports/multidomain-integration-20261205/`。
