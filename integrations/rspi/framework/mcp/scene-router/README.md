# scene-router · 跨场景遥感变化检测

本次交付以队友 54 项表为基准，去掉原表第 18 项 R057，保留 26 项检测与分析、27 项配套处理，覆盖 T01–T12、T14–T18。内置处理方法由业务流程按需执行。网页统一加载 scene-router，包含建筑任务，禁用独立建筑入口。T13 不注册，无需 MATLAB、工具箱或 GraphCut。双期 SAR 新增洪水不开放，三期 FloodViT、光学 WorldFloods 和 T12 通用 SAR 变化保留。升级后开启新会话。

[从零配置与复验](DEPLOYMENT.md) · [Apple 芯片 Mac 环境](MACOS.md) · [服务和策略](SERVICES.md) · [权重和校验](weights/README.md)

本地 stdio 服务，使用 [rs-change-review-agent](https://github.com/jqddd/rs-change-review-agent/tree/06ef4b05eec1023a373424852a7c8086d009af0c) 的 Router、受信任务绑定、注册表及选模流程。需要该公开仓库指定版本的完整源码。此目录仅封装协议、权重定位与宿主绑定。

以下工具表与 mcp.example.json 仅用于独立的离线调试。网页入口会按本轮原件动态绑定可用工具。

| 工具 | 权限 | 输入与约束 |
| --- | --- | --- |
| `route` | `readOnlyHint: true` | `task_id`，与批准的原文核对。每条连接只能选一次，只有返回 `status=routed` 才继续。T01 使用下方 Web 附件流程。 |
| `run_legacy` | `destructiveHint: true` | 默认 `{}`，可选 `priority` 为 balanced / recall / precision / speed。执行本地推理并写私有产物，每条连接只能尝试一次。 |

## 准备独立环境

使用 Python 3.11，以下示例在本目录执行。宿主与选择器共用轻量环境，检测器独立安装。

```bash
git clone https://github.com/jqddd/rs-change-review-agent.git /abs/path/to/source
export SCENE_SOURCE_ROOT=/abs/path/to/source
git -C "$SCENE_SOURCE_ROOT" checkout --detach 06ef4b05eec1023a373424852a7c8086d009af0c
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B -m unittest discover -s tests -v
```

无权重测试需要完整源码，覆盖 stdio、权限、越权参数及哈希变更。Windows 使用 `.venv\Scripts\python.exe`，环境变量用 PowerShell `$env:SCENE_SOURCE_ROOT` 设置。仅信任固定版本的本地源码与启动配置，部署方负责核对提交和工作树。

检测器依赖由固定提交的服务环境提供。先看 [环境对应关系](SERVICES.md#建筑配置)，部分服务复用其他服务的环境。以下以 changeformer_dsifn 为例。

```bash
export UV_PROJECT_ENVIRONMENT=/abs/path/to/detector-venv
uv sync --project "$SCENE_SOURCE_ROOT/mcp_services/changeformer_dsifn" --python 3.11 --frozen --no-install-project
```

按[权重清单](weights/README.md)准备所需文件。可在绑定前设置 `RSPI_MCP_WEIGHTS_DIR`，默认指向本目录的 `weights/`。绑定后路径进入批准配置，移动权重须重新绑定。BiFA 子进程在独立实例中重用原注册函数，定位外部权重，无须在源码目录写入文件。

## Web 日常接入

按 [服务配置](SERVICES.md) 安装各检测器并在项目外生成 `services.json` 和 `deployment.json`。后者包含宿主 Python、私有工作目录、获准服务、权重根和运行策略。一个进程只服务一个受信任的本地用户项目。模型和浏览器不得写入扩展、算法源码、部署配置、策略或私有工作目录。Pi 扩展逐轮建立跨场景连接。使用单独的 agent 目录，无需静态注册另一套建筑工具。

1. 在项目外创建受保护的 host.json，替换全部绝对路径。python 与生成部署时保持一致，project 指向用户打开的 RSPi 项目根。

```json
{
  "project": "/srv/project",
  "router": "/srv/RSPi/mcp/scene-router",
  "source": "/srv/rs-change-review-agent",
  "python": "/srv/router-env/bin/python",
  "deployment": "/srv/private/deployment.json",
  "standardBuilding": false
}
```

2. 在单独的 agent 目录配置语言模型，仅加载下方扩展。从 RSPi 根目录执行以下命令。升级后重新复制扩展、重启 Web 并开启新会话。保留 router 指向的完整文件夹，扩展从此处加载 `intake.mjs` 和隔离启动器。

```powershell
$env:PI_CODING_AGENT_DIR = 'D:\RSPiHost\agent'
$env:RSPI_SCENE_HOST = 'D:\RSPiHost\host.json'
New-Item -ItemType Directory -Force "$env:PI_CODING_AGENT_DIR/extensions" | Out-Null
Copy-Item ./mcp/scene-router/web.mjs "$env:PI_CODING_AGENT_DIR/extensions/scene-router.ts"
pnpm rspi web --host 127.0.0.1 --no-open
```

   如果语言模型凭据使用环境变量，在启动 Web 的同一终端用 `pnpm rspi --list-models` 确认所选提供方和模型出现在列表中。还需实际调用一次以验证凭据。Windows 用户环境变量更新后，已打开的终端可能仍保留旧值。请重新打开终端或仅在启动进程加载指定变量。不要把密钥写入项目、清单或日志。新会话若切换了提供方或返回 401，先核对上述配置。

3. 在授权项目普通对话里上传原件并提问，例如“请标出这两期森林覆盖变化，统计变化像素。”不要在执行中更换文件或排队。宿主只核对本轮 RPC 末尾引用的 inputs 直属文件。文字引用也能指向已有文件，用户必须逐次核实文件名、摘要、顺序、同地和对齐条件。内联截图不作为文件授权。多期 RGB 双图按明确确认的前后顺序处理。普通 PNG 不含地理面积依据。

4. 专业场景使用原始附件。系统读取可识别的文件头并在私有目录生成清单，缺日期、有效区、轨道、传感器、坐标系或配准证据会停止并提示。请随附件重新提交原问题及所缺观测信息。不能用上传时间或文件名代替真实观测日期。支持以下两种可选末行格式，每次使用一种。

   - `观测日期：2020-08-01、2020-08-12、2020-08-24` 按附件顺序填写，适用于无辅助文件且仅缺日期的情况。
   - `观测信息：{"roles":{"before":"f1","after":"f3"},"valid_for":{"f1":"f2","f3":"f4"},"dates":{"f1":"2020-08-01","f3":"2020-08-12"}}`。f1、f2 等依次对应本次上传的文件。该示例只描述双期观测及各自的掩膜。需要更多事实时可在同一对象提供 `facts`、`products`，遵循固定版上游 `mcp_services/cross_scene/attachments.py` 和相应产品契约。缺少真实依据请先核实。不要提供任务、算法、服务路径、权重或策略。

   在线监测分步续算只使用本项目、本会话最近一次核验产生的私有状态。新会话或进程重启后请重新初始化。同一请求包含历史和新增两份时序文件时，请说明各自用途和操作。若仍有歧义，核对附件标识并确认“初始化并更新”。取消确认不会使用旧状态代替新输入。

   对话遇到缺失的观测、事件或截止日期时，可按提示补充真实日期。不清楚时请取消，核实后再试。开放类别返回零候选时不能据此断言没有变化。若 IR-MAD 报有效不变样本不足，请核对重叠范围、有效区或可比波段，不会自动替换模型或波段。

   IR-MAD 仅用于光谱辅助筛查。两期光学反射率需要同传感器、同单位、匹配的波段和真实有效区。按部署说明显式核准 spectral 策略。普通 RGB 双图仍走原有 RGB 选模。光谱检测的 `verified` 表示产物已核验，`metrics.converged` 和 `metrics.iterations` 仅反映迭代状态。网页按候选像素数除以有效像素数报告占比。即使收敛，候选也可能包含云影、季节或配准差异，不能直接解释为实际变化面积。

   AnyChange 在整幅提取或点查时给出开放类别的候选掩膜。多个掩膜可重叠，计数不能当作真实物体数量。无候选、点查未命中均可能漏检。对整幅可提问“请找出全图开放类别变化候选，给出掩膜和数量。”大图按[上游裁片说明](https://github.com/jqddd/rs-change-review-agent/blob/b1a67c7b8070dc86e8c26cf83374b9043ddd6f0a/integrations/rspi/UPLOADS.md)在部署侧准备原生 256×256 窗口，核对实际观测日期、同网格和完整有效区。该后续提交的裁片脚本只用于输入准备。运行代码仍固定在本页指定提交。

5. 两期建筑原件走统一调度。确认顺序、同源、同地、网格可比和估计许可后，按上游规则质检、选模、检测、复核与统计。普通未知来源影像默认按 256 窗口筛选，即使边长为 1024 也保持此规则。仅当真实观测信息支持 1024 窗口且质检通过时，才可匹配 ChangerEx-R18。详见[建筑配置](SERVICES.md#建筑配置)。

### 既有配置兼容

未配置 deployment 的旧宿主仍可用 bind.py 和经审核的清单。旧模式需要项目外的 privateRoot、非建筑权重根 weights、检测器默认解释器 detector 和按服务覆盖的 detectors。新模式仅在显式配置 approved 且全部附件为 JSON 时使用此兼容入口，同时须配置 privateRoot 和 weights。

非标准 RGB 输入需要部署方预先核准相关服务、输入和数据依赖。可在宿主 JSON 增加 `"approved": [{"path": "/srv/private/legacy.json", "sha256": "完整文件摘要"}]`。这是对固定目标和资产集允许重新绑定本轮问题的明确授权。不要复用仅批准过一次的请求。配置须按下文的上游契约准备，保留 inputs、assets 及各项摘要，禁止使用上传文件作为服务配置。按 before、after、manifest、update、state 的相对顺序附上该目标要求的文件。上传清单只用于摘要匹配，推理读取宿主已核准且再次验签的原件及关联数据。同组输入的多个候选应使用同一配置，不同配置同时匹配会停止。普通图片无法代替专用清单、时序或点云数据。

### 本地回归

设置 SCENE_SOURCE_ROOT 后在本目录运行 `python -B -m unittest discover -s tests` 和 `node --test tests/*.test.mjs`。这些测试覆盖绑定、导出和扩展事件，真实模型仍需按上述网页流程验收。

## 单次离线绑定与调试

RGB 快捷入口只接收已对齐、同尺寸、按时间排序的原始 RGB PNG/JPEG。须由宿主确认影像同地、对齐、允许原生像素网格估计，排除展示用预览和未经批准的路径。绑定在 MCP 调用前完成，RSPi 无法替宿主检查这些隐藏输入。使用受控目录，禁止将用户上传的脚本、配置或模型提供的路径直接用作宿主参数。

| 任务 | 原生正方形边长（像素） | 检测服务 |
| --- | --- | --- |
| T02 道路 | 256 | mci_road |
| T03 混合地物二值变化 | 256 或 512 | 256 使用 multidomain 与 changeformer_dsifn 两个候选，512 使用 multidomain |
| T04 语义地类转移 | 512 | mambascd_second |
| T05 森林覆盖 | 256 | forest_change |
| T06 耕地二值变化 | 512 | multidomain |

```bash
.venv/bin/python -B bind.py \
  --question-file /abs/path/to/private/question.txt \
  --before /abs/path/to/private/before.png --after /abs/path/to/private/after.png \
  --work-root /abs/path/to/existing/private-output \
  --detector-python /abs/path/to/detector-venv/bin/python --confirm-alignment
```

例如将“找出两期光学影像里的混合地物二值变化候选，圈出发生变化的区域。”以 UTF-8 保存为问题文件。脚本检查权重 SHA-256，调用原生 `bind_pair` 并保留尺寸兼容且权重核验通过的全部候选。仅离线复现指定任务时可加 --task-id，Web 不传此参数，输出私有 `rspi.json` 路径。不要提交生成的文件。对于时序、多光谱、点云等其他任务（含 T07–T12、T14–T18），使用[配置模板](mcp.example.json)中的四个参数传入宿主已审核的问题文件、legacy 配置及各自 SHA-256。沿用上游 `agent_framework/scene_legacy.py` 的 `targets/services/work_root/question_sha256` 契约，宿主须审核服务命令、最小环境、权重、输入及引用资产哈希、输出目录和许可。模板中的权重变量不能重写已签定的服务命令。各任务另需对应环境及数据，注册入口不代表全部已部署。

仅独立调试时，将生成配置的 `mcpServers.scene-router` 合并至受信任项目的 `.pi/mcp.json`，或在 RSPi Web 设置 → 连接器与技能添加同名 stdio 连接器。默认 deferred，超时 900 秒。在 RSPi 根目录运行 `pnpm rspi mcp list --json`、`pnpm rspi doctor`。重试需新连接，换问题或输入须重新绑定。

## 结果边界

在启用私有 deployment 的统一网页入口，一次上传只授权本轮的分析连接。语言模型流式响应中断时，框架可在本轮重试。收到最后一步回执后不能再调用已关闭的连接，也不能改用终端或其他工具补算。请在新的会话中复测更新后的扩展。

用户明确询问变化区域数或斑块数时，单窗 RGB 快速路径会在宿主核验标签、摘要、全幅有效覆盖和像素数后，调用固定源码的 `algorithms.change_statistics.spatial.locate`。八邻域连通且至少 6 像素的区域计入区域数，更小的变化仍保留在像素数中。该统计只读取已交付的标签，原始掩膜、检测器、阈值和选模优先级不变。已有区域统计的回执直接沿用，无法核验时不补报数量。

上游私有回执只返回状态、原因和计数等摘要。宿主可在工作目录的 `legacy-*/invocations.json` 查看实际选模和产物哈希，掩膜在 `legacy-*/artifacts/`。RGB 掩膜使用原始 `pixel` 坐标，变化量单位为像素，无地理面积或 CRS 推断。对齐未独立核验，`estimate_only=true` 表示候选估计。任务不可用或需补充输入时停止，禁止替换目标。权重、影像和产物均不由此封装上传。

## 专用任务的权重与配置

参见[旧版专用模板和运行环境](DEPLOYMENT.md#4-旧版专用模板和运行环境)及[配置模板](templates/)。T08 的 R052、R056 和 T09 的 R061 使用独立外部权重根。IR-MAD、Dynamic World、C2C 不另需训练权重。以下四项沿用原有配置。

RGB 双图使用本目录 bind.py 和 cross_scene.selector，绑定器传递 RS_CHECKPOINT_ROOT。以下说明适用于使用 domain_review 的旧版任务配置。两种选择器的权重查找规则不同。

| 任务 | 登记编号 | 相对于部署源码根目录的路径 |
| --- | --- | --- |
| T10 滑坡 | R063 | RS-Weight/bbunet/bbunet_r18_state_dict.pt |
| T11 毁损 | R065 | RS-Weight/changeos/changeos_r18.pt |
| T14 城市变化 | R076 | RS-Weight/fc_siam_diff/net_final.pth.tar |
| T18 开放类别 | R090 | RS-Weight/anychange/sam_vit_b_01ec64.pth |

对照固定源码 configs/registry/models.json 的 checkpoint_files 及交接清单逐项核对路径、大小和摘要。在独立部署副本中按登记相对路径安放文件，再将检测器的 RS_WEIGHT_PATH 设为对应绝对路径。旧版 agent_framework/tool_selection.py 会从部署源码根目录按登记路径复核摘要。只改服务环境变量可能在预检时返回 backend_unavailable。T02、T04、T05 走旧版入口时也要提供 R031、R032、R040 的登记路径。请勿把运行时资产加入 Git。相同磁盘可为固定只读权重建立硬链接，更新时替换目录项，不要原地写入。

T07、T16 需要独立时序环境，本次使用 NumPy 2.0.2 与 pyxccd 1.1.1。T17 显著性检测另按固定源码 algorithms/m3c2/README.md 取得 CloudCompare 2.13.2 Windows x64 便携版。核验 runtime_package.json 内的 SHA-256，完整保留程序、DLL、许可证和 qM3C2 插件。在私有配置注册 m3c2，设置 RS_CLOUDCOMPARE_BIN 为绝对可执行路径或使用清单默认目录。C2C 的距离输出不能代替显著性检测。

服务开通以宿主核准的任务、输入清单、执行环境和部署资产为准。迁移到新机器需重建问题和任务绑定与 SHA-256，禁止复制旧机私有配置。
