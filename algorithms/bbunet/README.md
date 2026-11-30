# BBUnet：T10 新增滑坡

本目录接入作者的滑坡任务模型，不是普通建筑变化、滑坡易发性预测或建筑毁损模型。

来源：[官方仓库](https://github.com/links-ads/igarss-landslide-delineation)、[论文](https://arxiv.org/abs/2405.20161)、[官方论文权重目录](https://drive.google.com/drive/folders/1351hEZeY2T67aGhD-ONNyLN8Cq0cAfzX)。源码固定在提交 `ce34d3ac02b80d4db7e542203b7e534649a46352`，MIT 许可保留在 `LICENSE.upstream`，文件校验和及改动见 `UPSTREAM.json`。

## 实际使用的模型

官方 `bbunet_r18.pt`，来自上述目录，Drive 文件ID `1VIMgcq_5SyLWjo2jpMElvvWbkY9TbiLq`，140,937,574字节，SHA256：

```text
a5f2b9ec72d920daf5254d1eddafa8ee3a0bebd0430078cb00b943a73f669152
```

已读取实际 checkpoint 的 hparams，固定 BBUnet/ResNet18、12波段、256裁片、单通道 logits、35,167,128个参数。完整任务权重严格载入432个状态项，没有部分加载或随机权重兜底，也不需要另下载训练阶段的 SSL4EO 初始化权重。

原文件保留在 `RS-Weight/bbunet/bbunet_r18.pt`。部署使用同目录 `bbunet_r18_state_dict.pt`：从官方文件一次性提取完整张量，逐项验证张量值不变，用 `weights_only=True` 加载。派生文件与实际 hparams 固定在 `checkpoint.json`；后端核验 SHA256。`RS_WEIGHT_PATH` 只允许把同一固定文件放到另一个绝对路径，不能替换成别的权重。大文件不提交Git。

独立环境在 `mcp_services/bbunet/.venv`，Python3.11、PyTorch2.1.2+cu121、torchvision0.16.2、segmentation-models-pytorch0.3.3、NumPy1.26.4、rasterio1.4.4、MCP1.30.0。原作者没有固定所有依赖版本，这些是经过本机验证的工程版本。`six` 为旧 `pretrainedmodels` 导入所需的显式补充依赖。

## 输入契约

`prepare_inputs(analysis_manifest)`、`run_manifest(analysis_manifest, output_dir)` 的顶层路径必须绝对；清单内的文件可相对于清单目录。实际示例在 `RS-Dataset/mcp-smoke/t10/analysis_manifest.json`，为合成数据。

- `schema_version="0.1"`，`task="new_landslide_bbunet"`，`sensor="Sentinel-2"`。
- `before`、`after` 各有 ISO `date`、`processing_level="L2A"`、`bands`列表及显式0/1 `valid_mask`。`before.date < event_date <= after.date`。
- 波段顺序固定：`B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B11,B12`。每项有 `path,band,band_name,scale,offset,unit="surface_reflectance"`；`band` 从1开始。先按 `raw*scale+offset` 转成物理地表反射率，再按作者代码 clip 到[0,1]。普通DN常用scale0.0001；已校正基线偏移的数据必须填实际scale/offset，不能机械照抄。
- `terrain` 提供三个物理层：`elevation`（unit=`metre`）、`slope`（unit=`degree`）、`aspect`（unit=`degree`）。每层有 `path,band,scale,offset`，另需 `terrain.valid_mask` 与 `aspect_encoding="degrees_clockwise_from_north"`。坡度范围[0,90]，坡向范围[0,360]，北向0°、顺时针。RichDEM平地的未定义坡向-1必须通过显式有效区排除，不能当作真实角度。
- 所有栅格必须已经是同一投影、north-up、10m物理分辨率的256×256 GeoTIFF，CRS/仿射变换相同。多光谱低分辨率波段、DEM、坡度、坡向的准备和重采样应在上游完成，本工具不执行。
- `policy_path` 指向有名称的实验策略，默认 `configs/policies/bbunet_research_v1.json`：`sigmoid(logit) > 0.5`。严格大于与作者示例一致。默认值不是已完成真实事件校准的业务阈值。

三个物理地形层内部编码成四个模型通道，顺序为：

```text
elevation / 3000
slope / 90
(sin((aspect % 360) * pi / 360) + 1) / 2
(cos((aspect % 360) * pi / 360) + 1) / 2
```

**pi/360 是作者代码的半角编码，不能擅自换成常见的pi/180。**本包装采用作者数据集评估时的坡向取模方式，并完整记录。高程和坡度不额外clip。

## 输出与能力边界

输出公共 `InferenceResult`，包含独立run目录及：

- `landslide_probability.tif`：sigmoid数值，不是经验证校准的置信度；无效处-9999。
- `mask_label.tif`：0未达到阈值、1新增滑坡候选、255无效。
- `valid_mask.tif`：0/1联合有效区。
- `result.json`：输入hash、权重hash、实际设备、预处理、策略、耗时与限制。

有效区取所有光谱、地形、两期质量及地形质量的交集。无效像素在归一化后填0用于CNN计算，输出仍屏蔽；由于感受野影响，周边有效像素也可能受到缺测影响。没有自动云检测、配准、DEM派生、切块拼接或在线数据下载，不能静默丢DEM或降级成无DEM网络。

本机已验证官方任务权重严格加载，以及CPU/GPU真实MCP调用。源码等价检查中，本地工厂与原源码的432状态项及forward logits完全一致；这项检查使用随机输入，仅证明架构。当前业务输入仍是合成栅格，没有真实滑坡事件精度、完整无变化误报或跨事件泛化验收，不报告论文IoU。

MCP启动、验证命令见 `docs/mcp-t10.md`；证据在 `reports/mcp-t10-20261128`。
