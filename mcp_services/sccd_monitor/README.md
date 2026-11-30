# T07 S-CCD MCP 服务

启动：`uv --directory mcp_services/sccd_monitor run --frozen --no-sync python server.py`。使用此目录自己的独立Python3.11环境，不用旧MCI环境。详细输入/状态/边界见 `algorithms/sccd_monitor/README.md`。

工具：

- `rs_sccd_initialize_monitor`：参数 `analysis_manifest`、`output_dir`。
- `rs_sccd_update_monitor`：参数 `analysis_manifest`、`state_path`、`output_dir`。

路径均须绝对。`state_path` 是初始化或上次更新返回的 `monitor_state.json` 路径。

默认样例：`RS-Dataset/mcp-smoke/t07/manifest.json`、`update_manifest.json`；负例为 `wrong_identity_manifest.json`、`replay_manifest.json`。这是官方农业CSV的标准六波段适配演示，无农业事件GT，不是任意多光谱输入都经过场景验收。

初始化有历史拟合状态CSV，更新输出当前原生状态与光谱异常/断点摘要。它不输出作物品种、病因、永久土地用途变化，也不做整个栅格批量监测。无需神经权重或GPU。

CPU依赖：pyxccd1.1.1（官方Windows wheel）、NumPy2.0.2、Pillow10.0.1、MCP1.30.0。其它模型可继续使用NumPy1.x，其环境未修改。
