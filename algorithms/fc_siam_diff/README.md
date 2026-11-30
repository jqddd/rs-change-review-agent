# T14：FC-Siam-diff多光谱城市变化首版

已接入可严格加载的**13波段 Sentinel-2 L1C / OSCD复现配置**。它扩展多光谱城市变化，不提供S1/S2融合或所有地类变化；原计划优先的10波段配置仍缺匹配权重。

## 来源和权重

原架构来自 [rcdaudt/fully_convolutional_change_detection](https://github.com/rcdaudt/fully_convolutional_change_detection)，提交 `4dd83231f25319a7ebb16cbfa9912541ceabac9a`。本地 `vendor/siamunet_diff.py` 是带原作者署名的原文件，后端核验其SHA256。

本次找到的任务权重来自另一组研究者的公开复现实验：[smile-research/DeepEnsembles4ChangeDetection](https://github.com/smile-research/DeepEnsembles4ChangeDetection)，提交 `c0935a0377ea5ddad5303d65004889989e03646b`，路径 `Trained models/FC-Siam-diff/net_final.pth.tar`。发布者README说明在OSCD训练50epochs并使用原作者notebook，但没有附完整训练运行元数据、划分与逐项预处理配置；**不能称为原FC-Siam作者发布的官方权重，也不能宣称复现发布者分数**。

实际文件5,461,513字节，SHA256 `bae5c55b7c6c9cfd979538dc10930f5cf28d0a8825812d8e398487ab30bde96b`。143个状态项，首层 `[16,13,3,3]`，1,351,586个参数。使用 `weights_only=True`、`strict=True` 完整加载；没有训练、部分加载或随机权重兜底。

权重集中在 `RS-Weight/fc_siam_diff/net_final.pth.tar`，不提交Git。`checkpoint.json` 固定来源、原文件哈希、实际通道、原生分辨率和预处理依据。架构仓库未找到独立LICENSE文件；权重发布者README声明MIT但也未找到独立许可文件，来源记录保留这一事实，不据此推断更广的再分发权限。

## 输入及归一化

MCP工具 `rs_fc_siam_diff_detect_urban_changes(analysis_manifest, output_dir)`，资源 `rs://capabilities/fc_siam_diff`。顶层参数必须是绝对本机路径，清单内文件可以相对于清单目录。

清单 `schema_version=0.1`、`task=multispectral_urban_change`、`sensor=Sentinel-2`。before/after各有 ISO日期、`processing_level=L1C`、13项 `bands` 和0/1 `valid_mask`。before日期必须早于after。

固定通道顺序来自原作者all-band读取函数：

```text
B04 B03 B02 B08 B05 B06 B07 B8A B11 B12 B01 B09 B10
```

每项提供 `path,band,band_name,scale,offset,unit=toa_reflectance,native_resolution_m`。原生分辨率顺序为前4项10m、接着6项20m、最后3项60m。所有栅格必须**已在上游准备成相同的10m投影网格**。本工具不执行重采样，20/60m变为10m网格也不会创造细节。L2A没有B10，不能填零冒充13波段输入。

反射率先按raw×scale+offset恢复；同一期各波段必须使用相同仿射变换，以保持与原作者标量标准化的兼容关系。没有clip或逐通道mean/std。

原notebook先在每期完整场景上对全部通道计算**一个标量均值和标准差**，再切训练裁片。因此首版要求提供完整的归一化上下文，而非只把任意裁片当作完整场景：

```json
{
  "normalization_context": {
    "method": "per_date_scalar_scene_zscore",
    "scene_id": "your-original-scene-id"
  },
  "window": {"row_off": 16, "col_off": 24, "height": 96, "width": 96}
}
```

两期提供的栅格是完整上下文，网格一致，每期各自计算统计，**统计后才裁96×96窗口**。目前上下文最大1,048,576像素，不执行整图滑窗拼接。窗口坐标以栅格左上角为0，输出GeoTIFF仿射变换包含窗口偏移。

统计排除任何光谱波段缺测的像素；归一化后缺测位置填0。这是部署适配，原notebook未给出该NoData规则。QA用于输出有效区，不从统计中剔除有效但有云的反射率；源notebook同样没有独立云排除统计步骤。缺测或云仍可能通过感受野影响附近预测，不能把概率当成校准置信度。

`policy_path` 指向有名称的实验策略，使用原模型两通道log-softmax的argmax，class1为城市变化候选，完全相等时class0。

## 输出和验证

输出 `urban_change_probability.tif`、`mask_label.tif`、`valid_mask.tif`、`result.json`。Mask为0非候选、1候选、255无效；概率无效处-9999，保留窗口CRS和transform。记录实际设备、权重hash、输入hash、两期场景mean/std、有效观测量、窗口和策略。

独立uv环境支持CPU及CUDA，依赖固定在 `mcp_services/fc_siam_diff`；不升级已有环境。数据及契约检查与真实权重/MCP验证分别记录于 `reports/mcp-t11-t14-20261129/t14` 和总验证目录。

样例 `RS-Dataset/mcp-smoke/t14/analysis_manifest.json` 是128×144合成场景中的96×96窗口，光谱扰动没有城市变化GT。当前证明实际权重和接口能够运行，真实OSCD/独立城市精度、10波段配置和多源融合仍需后续验证。
