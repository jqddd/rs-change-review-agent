# 林地变化辅助复核

框架组可以给标准林地变化任务 T05 增加一个可选环节。ForestChat 仍负责预测。只有出现疑点且原图上下文可核实时，才让 MambaSCD-SECOND 查看整幅影像。每对整图至多追加一次语义检测。

**请始终展示原告警与原掩膜。** 疑点只表示需要再看一下。两套检测器都可能漏检，不能据此撤销提示、扣减面积、判定没有变化或宣称已消除误报。

## 接入普通会话

在[原绑定流程](README.md)中由宿主按请求开启。默认关闭，无需启用额外工作台或斜杠命令。仍由 Pi 提出任务，调用 `route` 和 `run_legacy`。服务端核对原问题、输入、服务与模型。模型无法自行授权额外影像或更改复核模式。

```python
from mcp_services.cross_scene.bindings import bind_pair

mcp_path = bind_pair(
    question_file=approved_question_file,
    before=approved_earlier_image,
    after=approved_later_image,
    work_root=private_request_directory,
    config=trusted_services_json,
    selector_python=domain_review_python,
    checkpoint_root=detector_project_root,
    confirm_alignment=aligned_estimate_authorized,
    forest_review=True,
    # 仅在输入为 256 小窗且取得对应原图的读取授权后传入
    # forest_context=(approved_earlier_parent, approved_later_parent),
)
```

命令行在原参数上加 `--forest-review`。小窗可另加 `--forest-context BEFORE AFTER`。不传开关时沿用原有流程。配置更新后重新绑定一次请求。独立调用 `run_adaptive` 的应用需要接入上述宿主绑定流程才能使用这项复核。

| 已对齐双期 RGB 输入 | 检测与复核 |
| --- | --- |
| 512 × 512 原图 | 启用后按原像素划分为四个不重叠的 256 × 256 窗口，依次运行 ForestChat，再按原位置拼回。四窗共用一次辅助判断。 |
| 256 × 256 小窗和对应原图 | 两期必须同时与同一角窗逐像素一致，且位置唯一。复核只标记当前小窗。 |
| 只有 256 × 256 小窗 | 保留检测结果，跳过整图复核。不放大影像，也不扫描上传目录寻找原图。 |

使用有效的 RGB PNG 或 JPEG，按时间顺序提交，单个文件上限 8 MiB。由宿主确认对齐并授权在原网格上估计，不进行独立配准。两期图像完全一致、分窗后某一角窗两期完全一致或输入规格不符时，按回执核对数据，不能报告零变化。对于 `speed` 和 `recall` 两种偏好，跳过辅助检测。其他场景走各自的原流程。

## 部署依赖

复用现有 `scene_review` 宿主、`domain_review` 选择器及两个检测服务的独立 CPU 环境。模型与中间结果留在部署端。每项推理串行执行。宿主应限制同机并发，避免占满内存。复核过程不要求外部模型密钥。

| 资产 | 部署端位置 | SHA-256 |
| --- | --- | --- |
| ForestChat | `RS-Weight/forest_change/Forest-Change_model.pth` | `15e9b59706654d93990479078f5a1f2243617efa8891022643436856814c849c` |
| MambaSCD-Tiny SECOND | `RS-Weight/mambascd_second/MambaSCD_Tiny_SECOND_SeK_0.2208.pth` | `836065516ceef09689fd3180d7aba8b8777523cb9c41b4e7ff982551d989ee4a` |
| 附加光学分级网络 | `RS-Weight/forest_change/forest_support_v1.npz` | `d3481df5602bc54ef56ca72cbe01d8dead70caa2df14e1c4ec1d9d85ae945c1c` |

位置均相对 `checkpoint_root`。完整分级使用单独交付的 269,026 字节 NPZ 文件，来源为团队用公开 JL1-CD-Trees 开发子集训练的光学辅助网络。按上游数据和模型的使用条件部署。加载时核对摘要和结构，禁止 pickle。缺少或损坏时，复核只用独立于分级的条件，覆盖范围可能缩小。要与完整版本对齐，请装好该文件，再核对回执中的 `support_grades_available`。

使用本仓库同版的 `forest_change` 和 `mambascd_second` 标准 stdio 服务。监测器只读取前向计算中已有的输出，不更改网络、预测阈值或掩膜。自定义适配器不能提供所需证据时，保留原结果，不据此标记疑点。筛查系数和条件已随[版本配置](../../configs/agent/forest-review-v2.json)交付。更换模型、传感器或目标定义后须重新验证适用性。

## 宿主展示与核验

1. 先检查原回执的 `status`。只有 `delivered` 可以按原流程交付。`needs_review` 等状态继续人工核实。任一窗口全空或全满时，不把整图升级为自动交付。
2. `forest_review.active_windows` 为仍需展示的原告警，`unresolved_windows` 为原流程待核实窗口，`flagged_windows` 为前者中建议额外复看的部分。四窗编号按左上、右上、左下、右下依次为 0 到 3。单独小窗编号恒为 0。不得将未标记的窗口解释为已确认变化。
3. 仅当 `forest_review.status` 为 `checked` 且疑点列表非空时，建议显示“模型判断存在分歧，已保留原始候选，请人工复核”。`not_triggered` 表示未达到触发条件，`priority_skip` 表示按偏好跳过。`unverified_context`、`resource_limit`、`service_unavailable`、`auxiliary_not_delivered`、`evidence_unavailable` 等均不能当作排除变化的证据。
4. 仅在本次私有 `legacy-*` 目录内读取产物。按 `invocations.json` 核对原检测文件。按 `adaptive_result.json` 中的 `forest_review.sha256` 核对 `forest-review.json`，再按其 `files` 校验派生文件、字节数和摘要。原输入摘要与窗口位置记录在私有报告中。禁止把私有路径、原图或完整日志传给大模型。
5. `forest-original.png` 保存原始 0/1 候选。存在疑点且附加图写入成功时，`forest-suspects.png` 仅复制疑点窗口内的原候选供额外着色，不代表逐像素误报标签。四窗的检测交付分别保存在 `primary-0` 至 `primary-3`，辅助证据单独保存在 `auxiliary`，不作为额外的森林变化结果发布。

如需停用，请移除绑定时的 `forest_review` 和 `forest_context` 参数并重新建立会话。关闭后 T05 恢复原生 256 × 256 双图输入契约。
