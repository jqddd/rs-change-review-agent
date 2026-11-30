# T07：官方 S-CCD / pyxccd 点时序监测

本实现直接调用 **pyxccd 1.1.1 官方 Windows 原生 wheel** 中的 `sccd_detect` 和 `sccd_update`。没有使用玩具拟合或简单图像差分代替 S-CCD。独立环境在 `mcp_services/sccd_monitor`，Python3.11、NumPy2.0.2、MCP1.30.0，CPU计算，无神经 checkpoint。不要把此依赖安装进原 PyTorch/NumPy1.x 环境。

来源：<https://pypi.org/project/pyxccd/1.1.1/>；官方 API：<https://pyxccd.readthedocs.io/en/stable/api/pyxccd.ccd.html>。wheel URL/哈希、安装源码哈希、教程固定提交均在 `UPSTREAM.json`；原许可证保留为 `LICENSE.upstream`。

## 提供的功能

- `rs_sccd_initialize_monitor(analysis_manifest, output_dir)`：用足够的历史观测拟合原生 S-CCD 状态，返回原生监测/等待模式，以及历史 trend/annual/semiannual 状态表。
- `rs_sccd_update_monitor(analysis_manifest, state_path, output_dir)`：用严格晚于保存状态的新观测执行原生递归更新，生成新的状态版本、原生光谱断点与异常状态摘要。
- 能力资源：`rs://capabilities/sccd_monitor`。

这是**一个像素或代表点**的标准六波段路线。没有实现整幅栅格逐像素批处理，也不直接给出作物品种、播种/收割日期、干旱/病虫害原因或永久土地用途转换。初始化包含统计拟合，是算法运行所需步骤；没有开放神经模型监督训练或测试入口。

## 输入数据

工具参数均为本机绝对路径。JSON `analysis_manifest` 示例结构：

```json
{
  "schema_version": "0.1",
  "identity": {
    "pixel_id": "field-a-point-1",
    "sensor": "Sentinel-2",
    "processing_level": "surface_reflectance",
    "bands": ["blue", "green", "red", "nir", "swir1", "swir2"],
    "units": "reflectance_scaled_10000",
    "spatial_reference": {"type": "unreferenced_point", "source_id": "stable-original-series-id"}
  },
  "series_path": "D:/absolute/path/series.npz",
  "policy_path": "D:/absolute/path/policy.json",
  "policy_sha256": "SHA256_OF_THE_POLICY_FILE",
  "as_of": "2025-09-23"
}
```

NPZ 只含三个数组：`dates[N]` 为 Python `date.toordinal()` 整数日期、`values[N,6]` 为按标准波段顺序的整数反射率×10000、`qa[N]` 为 cfmask 质量编号。六列不能用 RGB、RGB截图或任意替代波段凑齐。不是原始 Landsat Collection2 DN；需要事先按传感器真实比例和偏移转换，且明确 `processing_level`。TOA 与地表反射率不能混用更新同一状态。

QA编号：0晴空、1水、2阴影、3雪、4云、255缺测。Sentinel-2 QA60 原始位不能直接当 cfmask 输入；需要显式转换。此标准配置对晴空光谱有效范围做严格检查，越界值应在数据准备中有依据地标为缺测，不能静默截断或猜测单位。

输入日期须严格递增且不重复；早于 Landsat4 纪元或超出原生 int16 相对日期范围的数据拒绝。不得含晚于 `as_of` 的观测。初始示例策略要求至少24个晴空观测、晴空历史跨度至少730天；这是保守的开发门槛，不是模型必然可靠的保证。即使通过门槛，算法仍可能返回等待初始化状态，必须看 `monitoring_ready`。

`policy.json` 固定 profile ID、校准状态、历史门槛、p_cg、conse、anomaly_pcg、predictability_pcg、state_intervaldays 和 lam。示例采用作者默认统计参数，但农业阈值未校准；首版仅接受 `calibrated:false`，不能只改为true就声称已验收。策略文件的 SHA256 与参数都绑定保存状态。后续需要改变策略时应显式重新初始化。

若有真实地理网格，`spatial_reference` 可为 `raster_pixel`，同时提供 `crs`、六元素 `transform`、整数 `row` 和 `column`。没有地理参考的官方CSV不编造坐标，仅绑定其稳定 source_id。任何 pixel/sensor/processing_level/band/unit/grid 身份改变，旧状态均不能继续更新。

## 状态与结果

每次创建独立目录，不修改输入或旧状态：

- `monitor_state.json`：schema、算法版本、像素身份/策略、最后观测日期、输入历史哈希链及数组引用。
- `monitor_arrays.npz`：官方 rec_cg/min_rmse/nrt_model/nrt_queue，结构化数值数组，**无 pickle**。
- `seasonal_states.csv`：仅初始化生成，原生历史状态及列名；是历史拟合结果，不是过去已经发出的预警。
- `current_model.json`：有原生监测模型时保存其字段，包括 nrt_coefs；不把系数解释成作物类别。
- `result.json`：统一结果、诊断、输入/策略来源、CPU和依赖版本、耗时。

更新时 `state_path` 传上次结果里 `kind=monitor_state` 的 JSON路径。其配套NPZ必须位于同一目录、哈希正确、无object数组，且dtype/长度符合固定原生结构。NumPy ABI、pyxccd版本、身份和策略必须匹配。新观测首日必须严格晚于保存状态最后日期，禁止重播或回溯观测；旧状态文件不被覆盖。

原生模式1表示正常监测，2表示等待初始化，其他状态含雪、队列及可预测性未确认。`model_initialized` 与 `monitoring_ready` 单列，不能把程序执行成功等同于已建立可靠农业模型。原生 -9999 变化统计在主诊断中表示为 null，原始字段保留在 current_model 中。

## 样例及验证边界

默认 `RS-Dataset/mcp-smoke/t07` 使用作者固定提交 `80881ce265ef4f2cff7c58217223ea6ca2caac04` 的 `tutorials/datasets/3_crop_sentinel2.csv`。共502期真实观测，显式选择B2/B3/B4/B8/B11/B12，QA60>0映射为云，超出标准有效范围的晴空值标为255，日期排序并记录同日处理。具体来源/哈希/转换步骤见 `source.json`。

教程没有核实到反射率产品处理级别，样例身份明确写为 `unverified_author_tutorial_reflectance`，不伪称已核实地表反射率。QA60不包含完整阴影掩膜，不能视为完善农业质量控制。原作者教程使用灵活波段/5波段+EVI和trimodal配置；本样例是其数据的**标准六波段适配演示**，不是教程曲线/参数的完全复现。

361期历史（166晴空）初始化、141期新观测（65晴空）更新均真实调用官方原生实现，模式均为1。样例没有独立农业事件真值，不据此证明实际农业异常精度。

专用检查覆盖原生结果逐值对照、安全状态保存/恢复、正常季节与持久合成变化对照，以及日期/单位/未来观测/历史不足/错地块/策略变化/损坏状态/object数组拒绝。持续变化测试只证明流程响应，不是农业真实检出率。报告断点开始日期可能早于当前批次 `as_of`，不能直接当作当时已发预警；告警延迟尚未评估。

复查：`reports/mcp-t06-t09-20261128/t07`；仅复建官方CSV样例可执行 `prepare_demo.py <已下载CSV> <输出目录>`。这个辅助脚本不作为MCP工具暴露。
