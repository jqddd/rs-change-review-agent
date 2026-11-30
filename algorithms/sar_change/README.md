# T12：同模态 SAR 一般变化基线

工具 `rs_sar_detect_general_changes(analysis_manifest, output_dir)`，能力资源 `rs://capabilities/sar_change`，独立服务位于 `mcp_services/sar_change`。不需要神经网络权重，CPU执行；不包含训练、下载或任意代码执行工具。

采用双期已标定SAR的物理量差异：

```text
signed_change_db = 10*log10(after_linear_power/before_linear_power)
                = after_db - before_db
```

该公式与 [ASF NISAR Cookbook 的双期方法](https://asfopensarlab.github.io/NISAR_Cookbook/nisar-gcov-sarchangedetectionmethods/) 一致。这里实现的是对已准备GeoTIFF的本地数组分析，没有复现其NISAR HDF/isce3产品读取及处理链。Otsu、最小dB幅度门槛和退化分布回退是本项目显式实验策略，不冒充教程原参数或已校准业务规则。

## 输入清单

顶层参数必须为本机绝对路径，清单内部引用可以相对于清单位置。示例为 `RS-Dataset/mcp-smoke/t12/analysis_manifest.json`，是48×64合成栅格，非真实SAR或事件GT。

清单字段：`schema_version="0.1"`、`task="sar_general_change"`、`before`、`after`、`policy_path`及来源说明`source`。

每期观测必须有：

- `path`：准备好的单极化功率/后向散射GeoTIFF；`band`为从1开始的整数；`scale`、`offset`明确表示 `stored*scale+offset` 转到声明单位。
- `date`：ISO日期，before严格早于after；`source_id`为可追溯来源名。
- `sensor`：`Sentinel-1` 或 `NISAR`；前者要求C波段与IW/EW/SM模式，后者为已经提取成GeoTIFF的LSAR/L或SSAR/S，**不直接读取NISAR产品**。
- `frequency_band`、`instrument_mode`、`polarization`（VV/VH/HH/HV中的一个）、`orbit_direction`（ASCENDING/DESCENDING）、`relative_orbit`、`geometry_id`。
- `calibration`：`sigma0`或`gamma0`；`units`：`linear_power`或`db`。两期校准目标必须一致，但可分别声明功率或dB，工具会先各自转为dB。已是dB的数据不会再次计算数值比。
- `radiometric_calibrated=true`、`terrain_corrected=true`，以及显式0/1 `valid_mask` 文件。应由上游有效区屏蔽缺测、雷达阴影/叠掩等不可靠区域。

两期传感器、频率、模式、极化、轨道方向、repeat-track、geometry_id、校准目标必须相同，所有数据及质量掩膜必须有相同CRS/大小/仿射变换。元数据一致只证明声明和网格匹配，没有估计影像配准或证明实际观察几何无差异。

不接受原始DN、幅度、截图或无地理参考数组；不混用sigma0和gamma0。非正线性功率、NoData和非有限值被排除，两期质量和数据有效区取交集；没有共同有效像素时报错。工程范围限制为每幅最多4,194,304像素，准备后的后向散射须在[-300,100]dB，以便发现明显的单位/标定/NoData错误。该边界不是传感器科学标定标准。

## 实验策略

策略需有名称、版本、`calibration_status="experimental"`，实际内容、SHA256和最终数值阈值写入结果。

- `direction="increase"`：对 `max(signed_change_db,0)` 分割；`decrease`对应 `max(-signed_change_db,0)`；`both`对应绝对dB变化。方向表示散射增强/减弱，不表示建筑新增/拆除。
- `threshold_strategy="fixed"`：使用 `max(fixed_threshold_db, minimum_change_db)`，单位dB。
- `threshold_strategy="otsu"`：在共同有效像素上，按命名策略的直方图bins和样本要求计算Otsu，再取 `max(otsu, minimum_change_db)`。Otsu是当前场景自适应直方图分割，并不证明真实变化或概率置信度。
- 比较统一为严格大于。默认策略为 `configs/policies/sar_change_research_v1.json`，2dB最小门槛是**未校准工程值**。
- 常数、低动态范围、样本太少或不能产生有效双类划分时，明确记录退化原因，按已声明的 `use_minimum_change_db` 回退。恒定无变化/弱噪声不会被硬切成一部分变化；强一致偏移可以超过门槛并触发候选及警告，应另外复核几何/辐射条件。

没有执行斑点滤波、去噪、连通区域筛选或地形/水体过滤，避免把T08洪水规则强加给通用SAR任务。这些处理应作为独立上游/下游工具及新的验证配置。

## 输出

每次创建独立目录，公共 `InferenceResult` 包含：

- `signed_change_db.tif`：灾后/后期相对前期的有符号dB差异。
- `change_magnitude_db.tif`：绝对dB幅度，**不是概率或置信度**。
- `mask_label.tif`：0未达候选阈值、1SAR变化候选、255无效。
- `direction_label.tif`：0未达候选阈值、1增强候选、2减弱候选、255无效。
- `valid_mask.tif`：0/1联合有效区。
- `result.json`：输入和策略hash、实际阈值/回退、日期/物理单位/观察几何声明、计算设备、候选计数和限制。

连续栅格无效处为-9999，Mask无效处为255；CRS/仿射变换保持输入。仅报告像素数，不把不确定区域算为变化，也不自动报告平方米。

SAR散射变化可来自湿度、植被、斑点、几何和结构等原因。工具不输出建筑类别、毁损等级、洪水确认或因果解释。当前只有合成数值/坐标/协议验证，独立真实场景精度和默认策略适用性未验收。

## 独立环境与重跑

Python3.11、MCP1.30.0、NumPy1.26.4、rasterio1.4.4、Pillow10.0.1；环境和锁文件在服务目录，不修改原Conda环境。

```powershell
.\work\mcp-tooling\bin\uv.exe sync --directory .\mcp_services\sar_change --frozen
.\mcp_services\sar_change\.venv\Scripts\python.exe -B -m unittest discover -s tests/mcp -p test_sar_change.py -v
.\mcp_services\sar_change\.venv\Scripts\python.exe -B .\scripts\make_sar_change_fixture.py
```

实际运行证据见 `reports/mcp-t11-t14-20261129/t12`。合成样例在默认策略下有210个候选（114增强、96减弱），36无效像素，仅是确定构造的计算检查。
