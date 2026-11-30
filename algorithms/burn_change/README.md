# T09：dNBR 火烧变化候选

本目录提供独立的 CPU 光谱指数计算，MCP 入口为 `mcp_services/burn_change/server.py`。它不使用神经网络或任务权重。

## 来源和含义

参考 [USGS NBR](https://www.usgs.gov/landsat-missions/landsat-normalized-burn-ratio) 与 [RAVG 双期火烧评估流程](https://burnseverity.cr.usgs.gov/ravg/background-products-applications)。采用明确的未乘1000约定：

```
NBR = (NIR - SWIR2) / (NIR + SWIR2)
dNBR = NBR_before - NBR_after
```

前后日期相同光谱定义、处理级别和网格时，dNBR 可以描述光谱状态差异。阈值超过区域只是**火烧变化候选**，季节枯黄、干旱等也可能造成类似变化；没有现场标注和独立校准时，不能把指数直接当作确认火灾、严重度或建筑烧毁等级。

首版策略 `configs/policies/dnbr_research_v1.json` 使用0.2未缩放指数阈值，仅供工程核验。它不是 USGS 严重度分级、不是已校准事件阈值，不得通过修改字符串就宣称验证完成。本版仅接受明确 `experimental` 的命名策略；输出保存实际策略全文及 SHA256。

## 输入清单

工具 `rs_dnbr_detect_burn_changes` 接收 `analysis_manifest`、`output_dir` 两个绝对路径。清单中相对文件引用始终相对清单文件解析，不依赖进程工作目录。完整示例在 `RS-Dataset/mcp-smoke/t09/analysis_manifest.json`。

必需内容：

- `schema_version="0.1"`、`task="burn_change_dnbr"`。
- `sensor` 为 `Sentinel-2`、`Landsat-8` 或 `Landsat-9`。
- `before`、`after` 各含ISO日期，且灾前日期早于灾后；同一 `processing_level` 为 `surface_reflectance` 或 `toa_reflectance`。
- 每期的 `nir` 和 `swir2` 包含 GeoTIFF路径、1起始 `band`、明确 `band_name`、`scale`、`offset`。读取原值后先执行 `raw*scale+offset`，再计算指数，不能忽略加性偏移。
- Sentinel-2 NIR采用B8或B8A，SWIR2采用B12；Landsat8/9为B5/B7或SR_B5/SR_B7，前后必须用相同物理波段。普通RGB不能替代。
- 每期 `valid_mask` 为同网格单通道0/1质量图，1有效；调用方需在此前准备云、云影、烟及其它无效区，不能直接传未经转换的原始QA编码。
- `policy_path` 指定命名实验策略；不指定时采用项目原型策略。
- `source` 建议记录真实数据来源、准备过程或明确 `synthetic`。

所有波段与质量图须尺寸、CRS、Affine一致且有地理参考。本服务不自动重采样、配准、估计缩放或鉴定传感器来源。如果GeoTIFF有已识别光谱波段描述，描述不能与清单矛盾。

有效区是各波段GDAL mask、NoData、有限值、显式质量图、策略反射率范围及非零正分母的交集。无可比较像素直接报错，不能输出一张全零图假装没有变化。最大16,777,216像素；更大的场景先准备同网格子区。

## 输出

- `nbr_before.tif`、`nbr_after.tif`、`dnbr.tif`：float32、未乘1000、无效值-9999。
- `mask_label.tif`：uint8，0=阈值以下、1=候选、255=无效；NoData=255。
- `valid_mask.tif`：uint8，0=无效、1=有效，无NoData编码。
- `result.json`：指标、阈值和单位、策略hash、所有输入hash、来源和限制。

各GeoTIFF保留参考网格CRS与仿射变换。仅报告像素数量，不把投影平面面积冒充精确实地面积。每次调用创建唯一子目录，原图及策略文件不修改。MCP错误通过 `isError=true` 返回。

## 已验证范围

独立 uv 环境为 Python3.11、mcp1.30.0、NumPy1.26.4、rasterio1.4.4、Pillow10.0.1，CPU即可运行，没有GPU或模型权重需求。

14项检查覆盖公式方向、分母为零、同图零候选、质量/NoData、波段/日期/处理级别、错位拒绝、显式scale、加性offset、1000倍阈值误用和未校准策略拒绝伪装已验证。合成32×48投影网格生成90个可比较候选像素、42个无效像素。它只证明处理流程正确，不代表真实火灾精度。

可在本服务环境运行 `scripts/make_dnbr_fixture.py` 再生合成示例。实际MCP验收使用 `scripts/validate_manifest_mcp_services.py --server burn_change`。后续需要独立火灾事件、无火季节变化、云烟和不同植被资料进行阈值校准及效果验证；本次没有这些业务验收数据。
