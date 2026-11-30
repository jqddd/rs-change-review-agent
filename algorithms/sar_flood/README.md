# T08 Sentinel-1 新增开阔水面淹没候选

本模块实现可独立运行的本地 GeoTIFF 处理基线，再由 `mcp_services/sar_flood/server.py` 提供 stdio MCP 接口。它不使用神经网络权重，CPU 即可运行。

当前能力是**预处理 SAR 数据上的未校准洪水候选提取**，没有完成真实洪水事件精度或泛化验收。它不处理原始 SAFE 的辐射标定/地形校正，也不冒充 DAM-Net 或任意监督模型。

## 来源以及与 UN-SPIDER 脚本的区别

流程参考 [UN-SPIDER Sentinel-1 GEE 推荐实践](https://un-spider.org/advisory-support/recommended-practices/recommended-practice-google-earth-engine-flood-mapping/step-by-step)，包括灾前后比较、平滑、永久水体、地形及连通域过滤。[同一机构的可访问镜像](https://commons.un-spider.org/advisory-support/recommended-practices/recommended-practice-google-earth-engine-flood-mapping/step-by-step)。

源文明确说明 GEE `COPERNICUS/S1_GRD` 已转为 dB，示例将平滑后的 after 除以 before 并与经验阈值1.25比较。这是 **dB数值的商**，不能把1.25直接当作线性功率比阈值。

本实现因此明确登记为 **UN-SPIDER-inspired 本地线性功率比变体**，不称原脚本逐值复现，不复制其经验阈值：

1. `sigma0_db` 输入先转为线性功率 `p=10**(dB/10)`；明确标记 `sigma0_linear_power` 的输入直接使用。振幅、DN或SAR截图不支持。
2. 在两期共同的有效邻域内对线性功率做圆形窗口、有效像素加权平滑。窗口半径单位为像素；两期不对称NoData不参与任一期窗口，避免伪变化。
3. 连续指标为 `after_power/before_power`，对应dB变化为 `10*log10(ratio)`。候选要求比值小于策略阈值，且灾后功率换算的dB值低于策略中的水体上限。
4. 顺序排除永久水体、灾前水体、超过指定**度**数坡度的区域；再按4/8连通性和最小像素面积去除小连通区域。
5. 输出连续指标、过滤前后候选、共同有效区、策略和来源记录。

它只针对可能表现为后向散射下降的开阔水面。城市双散射、植被覆盖下淹没、湿土、雷达阴影、几何差异等仍可造成漏报/误报；不得据此声称覆盖所有洪水类型。

## 输入契约

工具参数为两个绝对本机路径：`analysis_manifest`（JSON）、`output_dir`（结果根目录）。每次创建唯一结果子目录，不修改输入。

manifest 首层必须有 `schema_version="0.1"`、`task_id="T08"`、`event_date`、`before`、`after`、`permanent_water`、`pre_event_water`、`slope`、`policy_profile`，可选 `valid_mask`。

每期SAR引用包含：

```json
{
  "path": "D:/prepared/before_sigma0.tif",
  "date": "2020-06-01",
  "sensor": "Sentinel-1",
  "source_id": "actual-scene-or-preparation-identifier",
  "instrument_mode": "IW",
  "polarization": "VH",
  "orbit_direction": "DESCENDING",
  "relative_orbit": 35,
  "units": "sigma0_db",
  "radiometric_calibrated": true,
  "terrain_corrected": true
}
```

SAR前后必须具有相同极化、轨道方向、相对轨道及模式；输入日期满足 `before < event <= after`。两种支持单位可分别声明，内部统一为功率，不能混淆振幅与功率。标定、轨道等声明会记录下来，但本工具不会重建原始SAFE元数据来替调用者鉴真。

辅助图要求：

- `permanent_water`：同网格0/1 GeoTIFF，1表示永久水体，包含 `reference_end_date`，不得使用事件后的观测。
- `pre_event_water`：同网格0/1 GeoTIFF，1表示灾前已经存在的水体，包含 `reference_date`；日期不能晚于灾前期，年龄不得超出策略约束。
- `slope`：同网格坡度 GeoTIFF，并明确 `units="degree"`，不能直接传DEM高度或百分比坡度。
- `valid_mask`：可选0/1质量图，1有效。各栅格自己的NoData、GDAL mask、非有限值也会形成共同有效区。

所有栅格必须有相同尺寸、CRS和Affine变换。本工具不静默重投影、配准、缩放或改变网格。多波段输入必须提供明确的1起始 `band` 索引，单波段默认1。单个输入最多4,194,304像素，较大的场景需要先按同一网格切块。

## 策略文件

`policy_profile` 指向单独JSON，记录命名规则及其SHA256。当前只接受明确的 `calibration_status="unvalidated_research"`；没有注册已校准的业务策略。

```json
{
  "schema_version": "0.1",
  "profile_id": "t08-synthetic-logic-v1",
  "calibration_status": "unvalidated_research",
  "method": "after_before_linear_power_ratio",
  "ratio_threshold": 0.4,
  "post_event_water_max_db": -16.0,
  "max_slope_degrees": 3.0,
  "smoothing_radius_pixels": 0,
  "smoothing_min_valid_fraction": 0.8,
  "min_component_pixels": 4,
  "connectivity": 8,
  "max_pre_water_age_days": 365
}
```

上面数字仅用于合成逻辑样例，**不是洪水业务推荐阈值**。真实事件应在独立开发集确定阈值、平滑与过滤参数，再冻结验证；不能用最终测试GT反向调整策略。永久水体/灾前水体/坡度缺失会明确拒绝，不跳过过滤后继续称为新增淹没。

## 输出契约

- `power_ratio_after_before.tif`：float32线性功率比，NoData=-9999。
- `backscatter_change_db.tif`：float32，对应上述平滑功率比的10log10，NoData=-9999。
- `raw_flood_candidate.tif`：未应用水体、坡度、面积过滤的候选。
- `new_flood_candidate.tif`：应用所有必需过滤后的新增开阔水面淹没候选。
- `valid_mask.tif`：0无效/1有效，nodata=None，所有网格格点有明确有效性代码。
- `result.json`：通用工具结果、逐步剔除计数、实际执行的过滤项、输入/策略哈希及边界。

两张候选图是uint8，0非候选/1候选/255无效；保留输入CRS、Affine变换、网格和NoData，有效区保存为内部GTiff mask。只报告像素面积，未擅自给缺少可靠面积解释的结果附加平方米单位。

结果只称 candidate，不确定洪水原因、事件真实性、灾害损失或建筑毁损等级。MCP错误通过 `isError=true` 返回；不是带失败字样的成功字典。

## 环境与验证

独立环境位于 `mcp_services/sar_flood/.venv`，锁文件一同保留。Python3.11、mcp1.30.0、numpy1.26.4、rasterio1.4.4、scipy1.11.4、Pillow10.0.1，无Torch、无模型权重、无需GEE认证。编译依赖在stdio读线程开始前初始化，不加载任何影像或模型。

`RS-Dataset/mcp-smoke/t08` 为原生80×80、10米UTM网格的**合成GeoTIFF样例**，可通过 `algorithms/sar_flood/synthetic_fixture.py` 重建。它不是实际地点的Sentinel-1观测；GT只用于测试，分析manifest不引用GT。12项专用检查覆盖单位、过滤、同图无变化、缺失辅助、时间泄漏、轨道/网格错误、共同平滑邻域和NoData。官方SDK实际连接、工具发现、资源读取、错误通道及两次完整处理已通过。

尚未获取/验证独立真实洪水事件GT，未认证GEE或下载/标定原始SAFE，未实现城市/植被下淹没专用模型。验证记录位于 `reports/mcp-t06-t09-20261128/t08`。
