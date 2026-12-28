# 从 RSPi 上传附件到变化分析

框架组从 [attachments.mjs](attachments.mjs) 调用。它是服务端模块，网页仍使用原有的项目鉴权、上传、会话和下载接口。用户提供问题和观测文件，专业输入清单由服务端在本次私有目录生成。支持 T01 至 T12、T14 至 T18，T13 识别后停止。这个入口不需要实验工作台、测试标签、批次编号或新的模型权重。

过去的跨场景实验中，普通双图直接绑定前后期。部分专业数据由特定数据集脚本预先生成清单，再进入选模与推理。新入口从附件开始，复用 [prepare_upload](../../mcp_services/cross_scene/uploads.py)、现有选择器和 [scene_router](../../mcp_services/scene_router/README.md)。下文所说的原始文件是满足产品物理条件的观测数据。传感器压缩包、未经定标的原始回波或坐标网格不一致的影像仍需先处理。

## 1. 网页与宿主各做什么

| 谁负责 | 需要提供或完成的内容 |
| --- | --- |
| 网页 | 保留用户原话，发送本次选中的附件 ID。没有明确日期时标明前后期。按需要收集有效区、事件日期、轨道、波段、定标依据或原图点选坐标。展示 `public` 中的进度、追问或分析结果。 |
| 宿主 | 核验账户、项目、附件版本、数据使用权限、配准及估计许可。限制大小、并发、运行时间和磁盘占用。提供可信部署配置，保管在线监测状态。决定允许发布的产物及下载权限。 |
| 本模块 | 校验摘要并复制授权文件，读取可靠元数据，识别任务与所需产品，生成私有清单和 MCP 配置。使用实际工具发现结果、合法候选及已有历史规则执行。复核回执、计数和文件，再生成简短分析。 |
| 算法服务 | 沿用现有各模型的原生环境、权重和输入约束。严格的专业条件见[逐项输入说明](UPLOADS.md#专业输入)。 |

## 2. 在 RSPi 后端调用

在仓库中保留本模块相对位置，使用 RSPi 现有 Node 运行环境。以下代码放在通过鉴权的服务端处理函数中。变量均取自宿主，示例以森林双图为例。RSPi 的 `POST /api/projects/:pid/uploads` 返回 `path`，其格式为 `inputs/文件名`。上传成功时固定文件版本，服务端保存它与用户、项目、附件 ID 的关系。不要接受浏览器自行指定的磁盘路径或摘要。

```js
import { pinUpload, runSceneC, publishProducts } from "./integrations/rspi/attachments.mjs";

// 在各次上传完成时调用。可用数据库中的随机 ID 代替 a、b。
const a = await pinUpload(projectRoot, firstUpload.path);
const b = await pinUpload(projectRoot, secondUpload.path);

// 在处理消息时只读取当前用户本次选择、授权仍有效的记录。
const uploads = { a, b };
const request = {
  question: "请标出两期影像中的森林变化，尽量少误报。",
  roles: { before: "a", after: "b" }
};
const deployment = {
  work_root: privateWorkDirectory,
  config: trustedServicesJson,
  selector_python: domainReviewInterpreter,
  checkpoint_root: deployedModelProject,
  confirm_alignment: alignedAndEstimateApproved,
  policy_by_profile: approvedPolicies
};
const params = { projectRoot, python: sceneReviewInterpreter, uploads, request, deployment };
const result = await runSceneC(params);
const files = result.public.status === "verified" && canDownloadForestMask
  ? await publishProducts(projectRoot, result, ["mask_label"])
  : [];
// 客户端只接收 result.public 和已授权的相对文件记录。
```

- `projectRoot` 是当前项目的绝对路径，`work_root` 是已存在的私有工作目录。二者不能相同或相互嵌套。服务配置、状态、日志及解释器放在用户不可写的路径。提供 [scene_review](../../mcp_services/scene_review/pyproject.toml) 和 [domain_review](../../mcp_services/domain_review/pyproject.toml) 对应解释器的绝对路径，`config` 指向包含 `mcpServers` 的受信配置文件，`checkpoint_root` 指向具备模型登记和权重的项目根目录。
- 多期影像及点云仅在宿主有证据确认对齐、用户允许相应估计时传 `confirm_alignment=true`。不执行旧 M3、不自动配准或重投影。T07、T16 和单期烧迹不要求双图对齐。T01 另传 [building_registration 和 building_backends](UPLOADS.md#建筑模型怎么启用)，专业产品按[策略说明](UPLOADS.md#表单字段与策略)审核 `policy_by_profile`。不存在全局默认批准。
- 普通调用使用本地任务解析与实际 MCP 服务，不主动请求外部大模型。T03 只有满足[历史排序条件](README.md#两种调用方式与历史成绩)才使用已核准先验。T01 有多个合法后端时，宿主可通过 `deployment.building_priority` 显式提供已批准的顺序，或选择下方的 Pi 路径。无法消除歧义时返回 `planner_required`。不按上传顺序、文件名或任意第一项选择模型。
- `publishProducts` 只认当前进程中同项目的核验结果对象。宿主逐项检查下载权限，传入产物类型白名单，按 `step` 和 `kind` 区分连续操作。仅发布支持的数据文件，不发布 Markdown 报告、配置、原始日志、监测状态。返回 `outputs/scene-c-…/…` 相对路径，可经当前项目授权的 `GET /api/files/:pid/…?download` 获取。项目成员权限不相同时须使用单独授权的资产服务，不能用项目共享目录替代按人授权。

T01 的可选模型、文件指纹和相似度依据按[建筑扩展说明](BUILDING_EXPERTS.md)单独启用。未配置时沿用原流程。

## 3. 已经由 Pi 驱动的会话

一次请求只走一种方式。若需要 Pi 自己调用工具，将上例的执行部分替换为下面的过程。`runInPrivatePiSession` 代表框架组已有的会话实现，调用步骤紧接在代码下方。

```js
import { finishSceneC } from "./integrations/rspi/attachments.mjs";

const session = await runSceneC({ ...params, prepareOnly: true });
if (session.public.status === "ready") {
  const prepared = session.private.prepared;
  const receipt = await runInPrivatePiSession(prepared, params.request.question);
  const result = await finishSceneC({ projectRoot, session, receipt });
  // 仅对 verified 的结果按第 2 节发布文件。其他状态只展示 public。
}
```

1. 用 `prepared.mcp_sha256` 核对 `prepared.mcp_config`，在独立的 Pi 配置目录加载本次 `mcp.json`。提交同一段原话，不把私有路径或文件内容交给语言模型。
2. 在同一 stdio 连接先调用 `route`，由服务核对任务。`route=scene_c` 依次执行 `inspect → detect → review → statistics`，只从 `inspect.backends` 选择。`route=legacy` 执行 `run_legacy`，传入 `priority: prepared.priority`。非 `routed` 状态停止。
3. 直接保存最终动作返回的 `structuredContent`，关闭这次连接后把该对象作为 `receipt`。只可收尾一次。禁止传入模型转述、浏览器回传对象或另一次会话的回执。跨进程部署使用下面的 Python 接口及自己的受控资产服务。
4. `ready` 仅表示输入绑定成功。仅 `verified` 有可交付结果。`needs_input` 和 `needs_clarification` 根据 `message`、`fields`、`reason_code` 补充资料后重试。`unavailable` 交给部署方核实。其他未完成状态全部停止，不发布中间文件，不能解释为零变化。

## 4. 自动识别的范围

`request` 的必填字段为 `question`。其余可选字段为 `roles`、`dates`、`valid_for`、`facts`、`products`、`profile`、`operation` 和 `priority`。`uploads` 只来自服务端的授权记录，ID 为 1 至 80 个字母、数字、下划线或连字符。缺少依据时使用表单补充，保留用户原话。`facts` 不得携带文件路径、命令、策略或服务配置。

| 输入 | 自动处理与补充条件 |
| --- | --- |
| 双图与有效区 | `dates` 是附件 ID 到 `YYYY-MM-DD` 的映射。读取 GeoTIFF 的 `DATE_ACQUIRED`、`ACQUISITION_DATE`、`SENSING_TIME`、`DATE_OBS` 并检查冲突。按真实日期排序，无依据时用 `roles` 标前后期。`valid_for` 从观测 ID 指向有效区 ID。云、缺测和遮挡不能靠影像外观判断。 |
| T01 至 T06 标准 RGB | 传符合[原网格处理要求](UPLOADS.md#原网格处理)的双图。指定区域、面积、矢量及对比图等参数放入 `products`。分区文件用 `roles.zones` 绑定。严格几何测量要求不降级为估计。 |
| T03、T06、T15 光谱产品 | 说明目标是光谱变化还是语义转换。提交符合要求的光谱栅格、真实波段与定标信息。高光谱的波长、带宽、好坏波段及辐射一致性证据由数据方给出。 |
| T06 多期农地转换 | 明确 `dataset=GOOGLE/DYNAMICWORLD/V1`、两季 `windows` 和 `source`。有唯一观测日、九类波段名及有效区时，可自动构建 `observations` 和类别顺序。同日多景先拼接。只有 RGB 时不能代替概率产品。 |
| T07、T16 时序 | 单个 CSV 或 NPZ 可自动绑定 `series`。需要监测点身份和截止日期。T07 连续两步用 `series/update_series` 标明两段，跨请求更新由宿主传 `deployment.monitor_state`，取自同一监测点上一次最后一步的 `host_state`。 |
| T08、T12 水体与雷达 | 两期或三期按产品区分。FloodViT 三期自动排序需事件日期，较近的灾前景为 `pre_event_1`，较早为 `pre_event_2`。原产品已有明确角色时按其角色绑定。读取明确的传感器、极化、轨向、相对轨道及处理信息。缺失时补充证据。永久水体、灾前水体和坡度等资料须指明角色。 |
| T09、T10、T14 分波段 | 支持整栈，或每个时相一套各带采集日期和唯一波段名的单波段 GeoTIFF。按产品要求确定波段顺序。dNBR 识别近红外和短波红外 2。缺少明确缩放、偏移或单位时按原产品说明补充。每期多文件须提供联合有效区。T10 另标地形文件，T14 另给归一化与窗口信息。单期 HLS 烧迹用整栈。 |
| T11、T18 | 提供地理参考、光学 RGB、日期和有效性依据。T11 另给事件日期，返回各损毁等级的像素数。T18 点选给出原图零基坐标与时相，无法解析时重新点选。 |
| T17 点云 | 自动识别 `x,y,z` CSV 表头。明确同一米制坐标系、垂直基准和覆盖情况。显著变化需要配准误差与来源，仍用 M3C2。 |

例如两期火烧影像分别为 `i1` 和 `i2`，对应掩膜为 `m1` 和 `m2`。若文件已明确日期、传感器、处理级别、波段与定标信息，可只发送以下业务字段。若数据没有写出真实的零偏移，需要据实补充 `facts.common.offset`。

```json
{
  "question": "请计算两期火烧迹地的 dNBR，统计变化面积并导出矢量。",
  "valid_for": { "i1": "m1", "i2": "m2" }
}
```

## 5. Python 与本地进程

```python
from mcp_services.cross_scene.workflow import analyze_attachments, finish_attachments

result = await analyze_attachments(request, uploads, **deployment)
# Pi 驱动时改用 prepare_only=True。连接关闭后由同一宿主调用
# result = finish_attachments(session["private"]["prepared"], receipt)
```

也可在仓库根目录使用 `python -B -m mcp_services.cross_scene.workflow`，从标准输入读一份私有 JSON，顶层只有 `request`、`uploads`、`deployment`。每个上传记录包含 `path` 和 `sha256`。`--prepare-only` 仅绑定。`--collect` 的输入仅含 `prepared` 和 `receipt`。标准输出是一份 JSON，退出码 0 对应 `ready` 或 `verified`，其他业务状态为 2。

17 类交付任务都有从满足条件的观测文件构造输入的路径。没有任务要求普通用户编写旧实验清单。持有已核准专业清单的宿主仍可独立使用 [兼容入口](UPLOADS.md)，不要把清单和新附件混在一起。监测状态、策略、服务目录和建筑登记仍须由宿主核准。私有目录为 `result.private.prepared.request_root`，在发布、保存必要状态及完成审计后由宿主按保留策略清理。
