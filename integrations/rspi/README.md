# RSPi 跨场景变化检测接入

本分支从 `feat/rspi-cross-scene-agent` 的 `f752253` 整理。普通请求使用 [scene_router](../../mcp_services/scene_router/README.md)，不加载实验扩展，不依赖样本编号、标签、批次清单、计分脚本或本机实验目录。宿主负责用户会话、上传授权、凭据和最终报告。本仓库提供路由、输入检查、推理与产物核验。

## 框架组接入入口

网页上传后从 [附件接入说明](ATTACHMENTS.md) 和 [服务端适配器](attachments.mjs) 开始。`runSceneC` 可直接执行，也可先准备、由 Pi 调用工具、再用 `finishSceneC` 核验。用户无需编写实验清单。

已掌握文件角色的宿主可按[上传和取件说明](UPLOADS.md)直接调用 [prepare_upload](../../mcp_services/cross_scene/uploads.py) 准备请求，RSPi 在日常会话中调用场景路由和获准动作，最后由 [collect_delivery](../../mcp_services/cross_scene/delivery.py) 复核交付文件。支持 T01 至 T12、T14 至 T18。T13 只保留意图识别。问题、文件、配置和回执都应由宿主保管。先前已有的建筑 Job 和五类双图接口继续可用。

## 已在使用 bind_pair 的双图接入

1. 用户发来原始问题和有序的双期影像。宿主只把当前用户有权读取的两份文件绑定到本次请求。在用户许可按原网格估计、部署方已确认输入对齐的情况下调用下方的 `bind_pair`。不要把路径、服务配置、授权或摘要的决定权交给模型。
2. 把返回的私有 `mcp.json` 作为该请求的 MCP 配置加载，向 Pi 提交同一段原始问题。对每个请求使用独立会话、独立的 stdio 连接。不要覆盖共享的全局配置或在不同用户间复用连接。无需注册斜杠命令。
3. 宿主模型读取 `mcp__scene_router__route` 的任务说明，提出一个 `task_id`。服务核对原问题和可执行范围。只有 `status=routed` 且 `route=legacy` 才调用 `mcp__scene_router__run_legacy`。用户没有提出偏好时传空对象。明确要求少漏检、少误报、速度优先时分别传 `recall`、`precision`、`speed`。
4. 用回执的 `status` 和 `reason_code` 判断能否交付。只在 `delivered` 时自动交付。对 `needs_review`、`needs_input`、`unavailable`、`needs_clarification`、`unsupported`、`failed` 等状态保留原因并停止。没有交付不能解释为零变化。
5. 单窗口运行的 `legacy-*/adaptive_result.json` 包含 `decisions`、`guidance` 和 `deliveries`。宿主按 `invocations.json` 的 `verified_artifacts` 核对文件和摘要。分块或派生统计时，只取最外层 `adaptive_result.json` 的 `verified_artifacts` 对应产物。再通过自己的资产与报告接口发布获准文件。模型只接收简短状态和允许公开的计数。禁止把私有目录或完整运行记录直接返回给模型。

## 用已有的运行环境绑定一对新图

在本仓库根目录，使用 Python 3.11 和 [scene_review 的依赖](../../mcp_services/scene_review/pyproject.toml) 运行宿主适配器。选择器用 [domain_review 环境](../../mcp_services/domain_review/pyproject.toml)。检测服务沿用各自原生环境和已核验的权重。RSPi 与算法服务需在部署端安装。下面的路径由宿主提供。

```python
from mcp_services.cross_scene.bindings import bind_pair

mcp_path = bind_pair(
    question_file=approved_question_file,  # UTF-8 原文
    before=approved_earlier_image,
    after=approved_later_image,
    work_root=private_request_directory,    # 已存在，位于上传目录之外
    config=trusted_services_json,
    selector_python=domain_review_python,
    checkpoint_root=detector_project_root,
    confirm_alignment=aligned_estimate_authorized,
)
```

也可以在同一解释器执行 `python -B -m mcp_services.cross_scene.bindings --help` 查看命令行参数。生成器只写新建的私有目录，不修改上传文件或正在运行的工作台。每次更换问题、顺序、文件、模型或授权都要重新绑定。不要接受客户端自行指定的服务器命令。

- `config` 可用部署端已有的 `mcpServers` 文件，或已安装全套服务时的 [服务清单](../../configs/agent/services.json)。Mac 原生部署可使用算法项目的 `work/mac-arm64/services.json`，选择器解释器为 `work/mac-arm64/envs/domain_review/bin/python`。使用实际虚拟环境的 Python 启动宿主，避免丢失虚拟环境路径。
- `checkpoint_root` 指向包含 `RS-Weight` 和 `Multi_change` 的算法项目根目录。检测服务须使用同一批权重。核对 [模型登记表](../../configs/registry/models.json) 的 `checkpoint_files`。服务端用独立的 `domain_review` 别名加载本分支 [selector.py](../../mcp_services/cross_scene/selector.py)，只暴露输入描述和候选筛查。它不进行几何配准，不重采样，不用数据集名称选模。
- 直接双图入口只支持已经对齐、允许估计的原生 RGB 输入。已知网格不符时停止。结果标为 `estimate_only=true`、`geometry_verified=false`。严格测量要求不能降级。缺少服务、权重或合法尺寸时，按回执补充条件。

| 标准产物 | 原生尺寸 | 部署服务 | 可用模型 |
| --- | --- | --- | --- |
| T02 道路变化 | 256×256 | `mci_road` | MCI-Road |
| T03 综合地物二值变化 | 256×256 | `multidomain`、`changeformer_dsifn` | BiFA-SYSU、ChangeFormer-DSIFN |
| T03 综合地物二值变化 | 512×512 | `multidomain` | BiFA-DSIFN |
| T04 语义地类变化 | 512×512 | `mambascd_second` | MambaSCD-SECOND |
| T05 森林变化 | 256×256 | `forest_change` | ForestChat |
| T06 耕地变化范围 | 512×512 | `multidomain` | BiFA-CLCD |

上述绑定器针对五类标准双图任务。上表尺寸指单个推理窗口。较大影像和附加统计的约束见[原网格处理](UPLOADS.md#原网格处理)。T01 可通过新入口创建专用作业，也支持[原 Scene C 作业](../../docs/scene-c-job.md)。专业任务可按获准文件和观测信息生成清单，或沿用[已批准的配置](../../mcp_services/scene_router/README.md)。仅启用建筑网页服务不会自动加载跨场景入口。

## 两种调用方式与历史成绩

[任务说明](../../agent_framework/scene_guidance.py) 按用户要收到的产物区分目标。[选择器](../../mcp_services/cross_scene/selector.py) 先核对任务、输入、服务和权重。只剩一个合法工具时直接使用。仅在 T03 标准检测、综合优先、原生 256×256 RGB、候选恰为指定的两套权重时，使用 [t03-reference.json](../../configs/agent/t03-reference.json)。它仅含执行时需要的范围、权重标识与两项汇总先验，不含样本或标签。先验来自同一批 12 对历史图的合并像素 F1，不能当作新图精度或置信度。文件和权重绑定变化时需重新校准并核准配置摘要。

- **普通 RSPi 会话**由 Pi 读取工具说明并提出任务。已有绑定的服务端不调用付费语言模型。命中上述条件时按历史 F1 排序，记录 `prior_rank`。其他多候选情形缺少规划器时返回 `planner_required`，不会随意挑一个。
- **宿主提供规划器**时，可在已授权的执行环境中使用下方接口，保留原有两阶段提示词。第一次规范化任务，存在多个合法候选时再询问模型。命中先验时记录 `prior_prompt`。模型只能在合法候选中选择。保留候选检查、受限回退、输入与产物摘要校验、全空或全满掩膜转复核。

```python
from agent_framework.adaptive import run_adaptive
from agent_framework.mcp_bridge import MCPBridge
from mcp_services.cross_scene.bindings import rgb_services

services = rgb_services(trusted_services_json, domain_review_python, detector_project_root)
bridge = MCPBridge(services, unique_private_run_dir, device="cpu", quiet=True)
bridge.discover()
trace = run_adaptive(
    bridge, authorized_planner, approved_question,
    before=approved_earlier_image, after=approved_later_image,
    confirm_alignment=aligned_estimate_authorized, guided=True,
)
```

该 Python 接口供已完成请求授权、文件冻结、任务范围核对和权限控制的框架调用。不要将它直接暴露为任意路径接口。规划器实现 `chat(messages) -> str`，每次返回一个 JSON 对象的文本。原比较使用 `deepseek-flash`、温度 0、关闭思考、JSON 对象输出、最多 180 个输出 token。若部署方另行启用外部模型，应由宿主决定并授权发送范围、凭据和费用。默认配置不含密钥、模型中继或外部推理调用。切换宿主模型、提示接口或权重后需要独立验收，不能承诺复现历史分数。

## 交接核对

- 在新会话中用已对齐的两幅图提出单一请求，例如“只标出林地覆盖变化”。应先核对任务，再筛查、检测和验证交付。把问题改成两个独立目标，或要求严格测量时，应停止并说明原因。
- 对 256×256 的综合地物任务，核对两套权重均可用时的 `guidance.selection` 与最终 `decisions`。查看 `status`，不能仅凭生成了文件就自动交付。
- 本目录只保留接入说明。运行代码位于 `agent_framework` 和 `mcp_services`，不需要另行恢复旧的实验工作台或历史成绩目录。请保留项目已有的算法、注册表、场景作业和报告接口。
