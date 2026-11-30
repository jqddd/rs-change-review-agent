# T18：AnyChange v1 + SAM ViT-B

本工具使用作者AnyChange原始双时相潜在匹配和单点查询流程，输出**类无关候选Mask集合**。不输出建筑/森林确定类别，不把候选数当真实对象数，也不把匹配分数当经校准的变化正确概率。

## 来源、权重与环境

- [AnyChange官方源码](https://github.com/Z-Zheng/pytorch-change-models/tree/190b07a2eb4c389a5dc3f72802c67f428cdfd6b7/torchange/models/segment_any_change)，固定提交 `190b07a2eb4c389a5dc3f72802c67f428cdfd6b7`，Apache-2.0许可保留在 `LICENSE.upstream`。
- 只保留AnyChange及作者修改的SAM推理相关源码，未导入无关训练框架。逐文件原始/本地hash和改动在 `UPSTREAM.json`。
- [SAM官方](https://github.com/facebookresearch/segment-anything#model-checkpoints) ViT-B预训练文件 `sam_vit_b_01ec64.pth`，375,042,383字节；本机从官方链接下载、ZIP CRC检查及受限张量载入通过。SHA256 `ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912`。该值为本机计算，未伪称发布者完整摘要。
- 权重集中在 `RS-Weight/anychange`，按 `checkpoint.json` 固定hash；完整314状态项由原SAM工厂严格加载，`weights_only=True`，没有任务训练或随机权重兜底。
- 独立uv环境在 `mcp_services/anychange`：Python3.11、MCP1.30.0、torch2.1.2+cu121/torchvision0.16.2、NumPy1.26.4、rasterio1.4.4、scikit-image0.22/SciPy1.11.4及固定辅助依赖，不修改原Conda环境。

源代码数值运算保留。适配仅包括轻量包导入、两个构造器的显式设备参数和受限SAM权重加载。显式设备在neck权重闭包捕获前确定；不在构造后搬迁模型。MCP启动在主线程预载惰性依赖并配置PyTorch线程池，避免Windows工作线程首次初始化阻塞。

## 两个工具

- `rs_anychange_detect_candidates(analysis_manifest, output_dir)`：自动生成SAM候选并执行原双期潜在匹配。
- `rs_anychange_query_point(analysis_manifest, output_dir)`：带一个原图坐标及所属时相的对象中心查询。
- 能力资源 `rs://capabilities/anychange`。

顶层路径必须绝对；清单内文件可相对清单目录。schema_version=`0.1`、task=`anychange_optical`，before/after分别声明ISO日期、path、sensor_type=`optical`、band_order=`[R,G,B]`、unit=`digital_number_0_255`、valid_mask。before日期必须早于after。

首版严格接收**同网格256×256、3通道uint8 RGB GeoTIFF和全有效0/1质量图**，CRS及可逆仿射变换一致。不接受截图、SAR、高光谱显示图、含缺测/QA0的裁片或缺少坐标的PNG。可以在上游显式准备有效裁片，本服务不自动修补、配准或重采样。

单点清单额外包含：

```json
{"point":{"x":172,"y":132,"temporal":"after","coordinate_system":"pixel_xy_zero_based"}}
```

`x=列,y=行`，在原256×256图像上从0开始，必须有限且0≤x,y<256；`before/after`映射作者的1/2时相。SAM内部将图像编码到1024，但Mask和点坐标返回原图，不把1024坐标暴露为原图点。自动工具遇到point字段会报错，避免默默忽略用户提示。

若SAM无法为点生成可用query Mask，服务明确报错并提示换点或检查策略；有query但最终没有变化候选时，合法返回空集合。两种情况都不能理解成确认没有实际变化。

## 实验策略

`policy_path` 指向命名experimental策略。默认是资源受限的points_per_side=8、points_per_batch=8、pred_iou_thresh=.5、stability_score_thresh=.95、box_nms_thresh=.7、area_thresh=.8、change_confidence_threshold_degrees=145、object_similarity_threshold_degrees=60。

原论文演示的提示网格可能不同，这里没有宣称复现论文评估协议。角度阈值沿用原代码 `cos(angle)` 转换，原匹配分数是**负余弦相似度**，不是角度或概率。固定采用归一化特征、双期匹配，不用自动Otsu、直方图匹配或未验证的最小区域后处理分支。

## 输出

- `mask_label.tif`：所有选中候选的并集，0未选中、1类无关候选、255无效。当前要求全有效输入，因此通常没有255像素。保留原CRS/transform。
- `valid_mask.tif`：0/1有效区。
- `candidate_masks.npz`：安全布尔 `masks[N,256,256]`，`allow_pickle=False`；允许重叠及N=0。
- `candidates.json`：每个候选对应的mask_index、原图xyxy框、面积和负余弦分数；记录原始提示点及其时相。
- `result.json`：实际设备、来源/权重/input/policy hash、资源策略、模式和限制。

每次创建独立目录。每次模型调用前后清理嵌入缓存，点模式也在异常时清理，不跨图片复用旧特征。候选框在原图范围内并校验xyxy顺序。

当前合成光学形状样例只验证代码、坐标、真实SAM/AnyChange和MCP可运行，没有语义或变化GT。真实新类别、新地区、无变化误报、季节/阴影/错位敏感性和提示稳定性仍需独立评估。ViT-H比较及ChangeStar训练备用未接入。

使用说明见 `docs/mcp-t15-t18.md`；记录见 `reports/mcp-t15-t18-20261129/t18` 和总验证目录。
