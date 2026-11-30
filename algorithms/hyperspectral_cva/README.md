# T15：高光谱 CVA＋Otsu 首版

此工具对已经配准、辐射可比的双期高光谱**地表反射率**计算光谱变化向量的欧氏长度，并按实验策略输出类无关变化候选。它没有神经网络或checkpoint，不输出地类转换、建筑/森林类别、变化原因或校准概率。

参考为 [changedet维护者的CVA实现](https://github.com/ashnair1/changedet/blob/f7ffc345046ac553c9d182670118cc6b061523fb/changedet/algos/cva.py)，MIT，固定提交和文件hash见 `UPSTREAM.json`。这里独立实现最小NumPy公式，未安装或依赖changedet（其新包环境要求与当前工程不同）。它不是高光谱论文作者的官方基准。12组固定随机光谱数组上，CVA幅度及Otsu阈值与该固定参考公式逐值一致；元数据、坏波段、阈值floor和缺测规则是本项目部署适配。

## 数值含义

对共同保留的波段集合 G：

```text
delta[b] = reflectance_after[b] - reflectance_before[b]
CVA_magnitude = sqrt(sum(delta[b] ** 2 for b in G))
candidate = CVA_magnitude > actual_threshold
```

符号差异逐波段保存在 `spectral_difference.tif`，不用角度表达全零向量，避免无变化时方向无定义。CVA幅度不是变化正确概率。它受保留波段数及选择影响，不同波段协议不能机械沿用同一阈值。

## 输入契约

MCP `rs_cva_detect_hyperspectral_changes(analysis_manifest, output_dir)` 的两个参数均为绝对本机路径。清单内文件可相对于清单目录。真实可运行样例在 `RS-Dataset/mcp-smoke/t15/analysis_manifest.json`，明确为合成数据。

清单顶层：

- `schema_version="0.1"`、`task="hyperspectral_cva"`。
- `normalization={"method":"physical_reflectance"}`。只使用物理反射率，不逐日期或逐影像重新zscore，不拟合数据驱动辐射校正。
- `band_policy={"good_band_strategy":"intersection","exclude_band_ids":[...]}`：两期同时good且未被显式排除的波段才参与。未知/重复排除ID报错。
- `policy_path`：冻结的有名称实验策略。

`before`、`after` 各自包括：

- ISO `date`，严格before早于after；非空 `sensor`、`sensor_type="hyperspectral"`、`processing_level="surface_reflectance"`、`radiometric_harmonization_id`。传感器及谐调ID必须相同。跨传感器光谱重采样、辐射谐调必须在上游完成。
- 8–512项有序 `bands`，每项包含 `path`、从1开始的 `band`、唯一 `band_id`、`wavelength_nm`、`fwhm_nm`、`scale`、`offset`、`unit="surface_reflectance"`、布尔 `good_band`。
- 首版覆盖300–2600nm光学反射高光谱，FWHM支持(0,500]nm。波长中心必须严格递增，两期相同位置的ID、中心波长与带宽一致（1e-6 nm数值容差）。字段单位明确为nm，不接受把微米数值直接填成nm。这里检查声明与一致性，不自动辨识传感器或核验完整光谱响应曲线；热红外温度/辐亮度等不是本反射率配置。
- 同波长/FWHM声明并不自行证明跨时相辐射可比，仍要求提供明确的谐调协议身份和上游处理记录。
- 显式0/1 `valid_mask`。所有保留光谱与两期QA的有效区取交集。被排除的坏波段不会参与数值和有效区运算，其NoData不传播到good-band结果。

至少保留8个共同good波段；只接受同网格、同CRS与相同有限可逆仿射变换的GeoTIFF，不自动配准或重采样。最多1,048,576个空间像素，且保留通道数×像素数不得超过16,777,216。空间分辨率不写死；只报告像素数，不能据此声称面积精度。

先按 `raw*scale+offset` 还原反射率。scale必须为正，scale/offset必须显式给出。共同有效区中的保留反射率暂限[-0.1,1.5]；超出时检查单位、辐射处理和有效区，工具不静默clip。RGB截图、SAR和未知DN不能作为该输入。

## 阈值策略

默认 `configs/policies/hyperspectral_cva_research_v1.json`：

- `method="hyperspectral_cva_l2_reflectance"`、`magnitude_unit="reflectance_l2"`、非空 `profile_id`、`calibration_status="experimental"`。
- `threshold_strategy="otsu"`：256bins，至少32有效样本、至少0.005幅度动态范围；实际阈值为Otsu与实验floor0.06的较大值。
- 常数、弱动态范围、少样本或无法形成两类时，按明确的 `use_minimum_magnitude` 规则回退floor并记录原因。全幅强统一差异可全部成为候选；零/弱差异不被强制分成一半变化。全幅响应也可能来自辐射偏差，工具不能据此确定事件。
- 可选 `threshold_strategy="fixed"` 与显式 `fixed_threshold`，仍受同一minimum_magnitude约束。

0.06和其他默认参数都是未校准工程策略，不是普适高光谱业务阈值。真实数据应在独立开发资料上校准并冻结，不能看测试GT选阈值。

## 输出和运行

公共 `InferenceResult` 包含唯一run目录、输入/策略hash、保留/排除波段、实际阈值及回退原因、有效区和耗时。产物：

- `cva_magnitude.tif`：单通道L2幅度，float32，无效处-9999。
- `spectral_difference.tif`：按保留波段顺序的有符号差异，float32，无效处-9999，band description记录 `after_minus_before_<band_id>`。
- `mask_label.tif`：0未达阈值、1光谱变化候选、255无效。
- `valid_mask.tif`：0/1；`result.json`：完整追溯记录。

GeoTIFF保留CRS和transform。无效值不算变化或未变化。输出类无关，不将幅度大解释成具体地类、毁损或原因。

独立环境为 `mcp_services/hyperspectral_cva/.venv`，Python3.11、MCP1.30.0、NumPy1.26.4、rasterio1.4.4、Pillow10.0.1，CPU，无GPU/权重需求。不更改原Conda环境。

```powershell
.\work\mcp-tooling\bin\uv.exe sync --directory .\mcp_services\hyperspectral_cva --frozen
.\mcp_services\hyperspectral_cva\.venv\Scripts\python.exe -B -m unittest discover -s tests/mcp -p test_hyperspectral_cva.py -v
.\mcp_services\hyperspectral_cva\.venv\Scripts\python.exe -B .\scripts\make_hyperspectral_cva_fixture.py
```

33项专用检查、两次真实CVA运算及12组参考公式比较通过。证据在 `reports/mcp-t15-t18-20261129/t15`，真实MCP协议由公共验收脚本另行记录。合成样例170候选、36无效不是准确率。没有独立真实高光谱场景GT验收，也没有部署HyperSIGMA微调增强路线。
