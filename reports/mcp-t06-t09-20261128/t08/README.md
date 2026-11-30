# T08 工具实现验证

工具 `rs_sentinel1_detect_new_flood` 已实现并在自身独立uv环境中完成真实stdio MCP调用。算法目录 `algorithms/sar_flood`，服务目录 `mcp_services/sar_flood`，输入格式和方法区别见算法README。

## 已完成

- 本地已标定、地形校正Sentinel-1 GeoTIFF输入；明确sigma0 dB/线性功率，统一到功率域平滑和比较。
- 同网格/CRS/变换、时间顺序、极化/相对轨道/方向、SAR准备声明与辅助栅格检查。
- 必需永久水体、灾前水体、坡度过滤及连通域最小面积，缺失不降级伪称新增淹没。
- 连续线性比值和等价dB差、过滤前后候选、有效区及完整输入/策略来源。
- GeoTIFF地理参考、NoData和内部mask保留，输入不修改，唯一结果目录。
- 12项专用单元检查通过。
- 官方MCP SDK完成initialize、tools/list、能力资源读取、缺文件isError及两次真实运算；每次150个已知合成候选像素，run_id和产物路径各异。

## 科学口径

UN-SPIDER原GEE教程对已转dB的after/before数值求商，示例经验阈值1.25。本实现是明确登记的**线性功率比变体**，不复制该数字、不称原脚本逐值复现。使用after/before功率比下降与灾后低后向散射，再做水体/地形/连通域过滤。

当前策略是 `unvalidated_research`，只输出开阔水面淹没候选。没有真实洪水GT精度结论、事件泛化、GEE在线连接、原始SAFE标定或城市/植被下洪水能力验收。CPU算法不需要GPU或神经网络权重。

`RS-Dataset/mcp-smoke/t08`明确标记synthetic_fixture，是生成的80×80 GeoTIFF，不能被描述成真实Sentinel-1洪水案例；150像素仅证明受控逻辑执行正确，不是洪水IoU/F1。

## 证据

- `stdio_protocol.json`：真实SDK会话、结构化输出、两次完整结果。
- `unit_tests.log`：12项检查日志（现有*.log忽略规则生效）。
- `source_audit.json`：原流程来源、单位方向及本地变体定义。
- 各输出完整路径记录在MCP结果artifacts中。
