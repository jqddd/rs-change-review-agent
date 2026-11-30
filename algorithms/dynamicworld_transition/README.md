# T06 Dynamic World 多期转换候选

这是一个消费**已导出 Dynamic World V1 概率产品**的本地 CPU 算法，并不是新训练的耕地分类网络。它生成限定条件下的 `crops → built` 候选和多期支持证据；不确认永久用途，不确认法定耕地，不提供逐栋建筑或任意 RGB 变化检测。

## 来源及本次范围

产品定义来自 [Google 官方 Dynamic World V1 数据目录](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1)，官方网络与示例见 [google/dynamicworld](https://github.com/google/dynamicworld)。产品为 Sentinel-2 衍生、名义10m、九类概率和地类标签。九概率顺序为：water、trees、grass、flooded_vegetation、crops、shrub_and_scrub、built、bare、snow_and_ice。

这里新写的是显式时序策略，不是 Google 已发布的“永久用途转移”功能。没有复制其 TensorFlow 模型或声称运行其神经网络。在线 Earth Engine 获取、账户授权、本地 TensorFlow 推理与真实区域精度**均未验收**。已有导出产品可以离线处理，不需要神经任务权重。

## 输入清单

接口参数为 `analysis_manifest`、`output_dir`，均为绝对本机路径。清单最小内容参考 `RS-Dataset/mcp-smoke/t06/analysis_manifest.json`：

- `schema_version: "0.1"`、`dataset: "GOOGLE/DYNAMICWORLD/V1"`。
- `source.kind` 为 `exported_dynamic_world` 或明确 `synthetic_fixture`，并用 `description` 说明准备方法；这是调用方声明，不等于本工具在线认证过数据出处。
- `probability_band_order` 显式声明九个官方概率波段，顺序必须正确；GeoTIFF若有波段名，也必须一致。
- `policy_path` 指向一个命名 JSON 策略，`policy_sha256` 必须与其完整内容一致。当前只接收 `experimental_unvalidated` 策略，避免未经校准的阈值被误标为业务可靠阈值。
- `windows.before/after` 各有 ISO `start/end`；两窗不得重叠，起止月日必须相同，便于先建立有限的同季节比较。它不能代替当地作物历标定。
- 每个 `observations` 项有唯一 `id`、唯一 ISO `date`、`period`、`probabilities` 九波段浮点 GeoTIFF 路径，以及 `valid_mask` 单波段0/1质量图路径。

概率必须是0..1，不接受标签图或RGB截图；有效像素九类概率和必须在策略规定容差内接近1。GeoTIFF必须有投影坐标系且单位可换算为米、名义10m、north-up；所有输入尺寸/CRS/仿射变换必须匹配，不自动重投影、配准或重采样。NoData和质量mask共同决定可用像素。最大像素数/观测数由有哈希的策略约束，超大场景需要先准备一致网格的瓦片。

## 候选规则

前后窗各自独立聚合，后窗不参与前窗选择或地类合成：

1. 在有效像素上计算九概率时序均值及其argmax地类。
2. 统计有效日期数、时间跨度和相邻有效观测最大缺口；不满足最低覆盖要求的位置输出为无效/观测不足。
3. 分别统计前窗“高概率crop且为top1”和后窗“高概率built且为top1”的观测数、比例、支持跨度。
4. 候选需前窗合成类为crops、后窗为built，两窗目标支持满足策略，且后窗最后一次有效观测仍支持built。

有限窗口的持续性仍不能证明“永久”。收割后裸地、短暂built、原有built或云下观测不足不会被直接升级为明确用途转换。默认策略数值只是工程样例，没有在独立真实数据上校准。

## 输出含义

- `candidate_mask.tif`：uint8，0=无候选，1=crop-to-built候选，255=无效/观测不足。NoData=255，不能把255当变化。
- `landcover_before/after.tif`：0..8官方类别编号，255=无效/观测不足。
- `valid_mask.tif`：两窗都具备足够可比较观测的0/1区域。
- 两期有效观测数、crop/built支持数、支持时间跨度与比例GeoTIFF。
- `result.json`：策略及其hash、输入文件hash、类别/NoData/坐标信息、候选与有效像素数、局限、耗时。

所有空间输出保留原CRS、仿射变换和网格；仅报告像素数量，不把投影面积冒充精确实地面积。不同run创建独立子目录，不修改输入。概率和目标支持比例不是经校准的可信度。

## 环境与实际验证

MCP服务在 `mcp_services/dynamicworld_transition`，独立uv环境固定 Python3.11、NumPy1.26.4、rasterio1.4.4、Pillow10.0.1、mcp1.30.0。无PyTorch/神经权重/GPU依赖。

工具名 `rs_dynamicworld_detect_crop_conversions`，能力资源 `rs://capabilities/dynamicworld_transition`。server启动时主线程导入GDAL/rasterio，未在服务发现时打开输入文件或执行分析。

`RS-Dataset/mcp-smoke/t06` 是16×16人工概率数据、名义10m投影网格，**非真实遥感效果数据**。13项专用检查已验证候选、收割、短期变化、原有built、云/不足观测、概率异常、错位/错误单位、策略hash和时间窗隔离。真实stdio检查包含工具/资源发现、缺文件错误及两次正常计算；预期16候选、32无效像素、输入hash未改变。

运行验证：在项目根目录使用本服务的uv环境执行 `scripts/validate_manifest_mcp_services.py --server dynamicworld_transition`。该脚本会真正启动服务，无需大模型/API Key；不会证明农业场景精度或Agent自主调度有效。

## 使用真实产品前

需要在有授权的 Earth Engine 项目/Code Editor 或其它可信数据流程中导出前后窗的**多日期九概率**与对应有效区；同一天多景先在共同网格合成，不能把重叠景当独立日期。固定投影、10m仿射网格与范围，保留云影掩膜，不要把导出填充值当有效0概率。记录产品asset IDs、算法版本（若可取）、日期、导出方式及质量处理。

本工具不自动认证GEE、不发起导出任务、不暗中下载地理数据。待真实多期产品与转换标签就绪后，需要验证季节窗口、阈值、持久时间、观测缺口，以及收割/休耕/轮作/季节变化负例，才能发布更强的业务能力。
