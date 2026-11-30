# T12 同模态 SAR 一般变化实现记录

日期：2026-11-29。实现 `algorithms/sar_change` 和独立CPU MCP服务 `mcp_services/sar_change`，工具 `rs_sar_detect_general_changes(analysis_manifest, output_dir)`，能力资源 `rs://capabilities/sar_change`。

采用已标定功率对数比/等价dB差分；两期显式单位可以分别为功率和dB，校准目标、极化、轨道、几何声明必须一致。仅支持已准备的Sentinel-1/NISAR GeoTIFF，不读原始DN、SAFE、NISAR HDF或运行isce3处理链，不给变化自动贴建筑/洪水语义。

## 验证证据

- `tests.log`：26项专用检查通过。覆盖功率/dB数学等价、混合声明单位、scale/offset、Otsu已知双峰、恒定/低方差/少样本显式回退、强统一偏移、方向/严格阈值边界、输入校准/轨道/极化/日期/质量/坐标拒绝、NoData及不覆盖输入输出。
- `native_smoke.json`：独立环境直接运行同一合成GeoTIFF两次的公共结果；两次均210个候选，114散射增强、96减弱，36无效。检查输出唯一目录及网格一致；源输入不变。
- `summary.json`：环境、检查数量、数值检查及限制摘要。
- 全组真实MCP协议和配置验收由根任务统一记录。该目录内的直接调用证据不代替MCP stdio验收。

默认策略采用Otsu及2dB最小幅度门槛，均为未校准实验策略。常数、低动态范围、少有效样本回退到显式门槛，记录原因，不强迫无变化图分出一部分变化。强统一偏移可超过门槛，应复核辐射和几何原因。

公式主源为ASF NISAR Cookbook的pair-wise部分，本地GeoTIFF适配和Otsu门槛不等价于完整教程产品链。算法和来源说明见 `algorithms/sar_change/README.md`、`UPSTREAM.json`。

当前数据明确为合成SAR，不是实测散射或真实事件GT；没有独立场景精度、斑点稳健性、因果语义或业务阈值验收。CPU实现不需要GPU、神经权重或训练。
