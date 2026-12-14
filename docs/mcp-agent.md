# Lagent + MCP 统一 Agent 入口

这次复用仓库 `lagent-main` 中的 `ReAct`、`ReActProtocol`、`ActionExecutor` 和 `ActionReturn`，为已有 MCP 算法库增加客户端适配层。没有替换原网络实现，也不需要把各算法依赖安装到 Agent 环境中。

执行链路为：用户指令 → Lagent 将工具说明交给 DeepSeek → 模型输出工具名和 JSON 参数 → MCP 适配器校验参数 → 独立算法进程执行 → 结构化结果或错误返回 Lagent → 模型决定下一步或给出中文回答。

## 本机启动

当前机器的独立 Agent 环境位于 `agent_runtime/.venv`。在项目根目录的 PowerShell 执行：

```powershell
$env:PYTHONIOENCODING = 'utf-8'
& .\agent_runtime\.venv\Scripts\python.exe .\scripts\run_mcp_agent.py --services tinycd,mci_road
```

程序会先通过真实 MCP 协议发现工具。Key 的读取顺序为：当前进程的 `DEEPSEEK_API_KEY` → 当前 Windows 用户保存的本应用凭据 → 终端隐藏输入。Windows 上首次隐藏输入后自动保存，后续 Agent 和选路测试共用，不必重复输入。不要把 Key 发到聊天、代码或配置文件中。

也可以先在 CMD 中单独保存或更换 Key（一行执行，随后隐藏输入）：

```cmd
D:\AIProjects\Change-Agent\agent_runtime\.venv\Scripts\python.exe D:\AIProjects\Change-Agent\scripts\manage_deepseek_key.py --set
```

同一命令的 `--status` 只显示是否保存，`--delete` 只删除本应用凭据；两者均不打印 Key，也不改变已有环境变量。环境变量有值时仍优先使用环境变量。

凭据由 Windows Credential Manager 管理，目标名为 `rs-change-review-agent/DeepSeekAPI`，使用当前用户、本机持久化的通用凭据；不保存明文 `.env`，不随 Git 上传。换电脑或 Windows 用户后需要重新配置。以前仅使用隐藏输入的运行没有保存 Key，所以启用本功能时还需输入一次。实现依据：[Microsoft CREDENTIAL](https://learn.microsoft.com/en-us/windows/win32/api/wincred/ns-wincred-credentialw)。

然后输入包含输入路径的任务，例如：

```text
请实际检测建筑变化。变化前为 D:/AIProjects/Change-Agent/Multi_change/demo_images/A.png，变化后为 D:/AIProjects/Change-Agent/Multi_change/demo_images/B.png。请返回变化像素数、Mask 路径和结果限制，用中文回答。
```

也可以一次性运行并要求存在成功的真实工具调用（PowerShell 续行符为反引号）：

```powershell
& .\agent_runtime\.venv\Scripts\python.exe .\scripts\run_mcp_agent.py `
  --services tinycd,mci_road `
  --image-before .\Multi_change\demo_images\A.png `
  --image-after .\Multi_change\demo_images\B.png `
  --require-tool `
  --question '请实际检测建筑变化，使用提供的影像路径，返回变化像素数、Mask路径及限制，用中文回答。'
```

`--services all`（默认）会提供全部已发现的工具；用逗号分隔可只暴露当前任务需要的服务。`--model` 默认采用当前项目使用的 `deepseek-flash`，可改为账号支持的其他文本模型。这里使用原 Lagent 的文本 ReAct 协议，不是 DeepSeek 原生 `tool_calls` 协议，也不声称复现论文原 LLM 的实验成绩。

对 T06–T18 使用相应任务的数据清单，例如：

```powershell
& .\agent_runtime\.venv\Scripts\python.exe .\scripts\run_mcp_agent.py `
  --services burn_change `
  --analysis-manifest .\RS-Dataset\mcp-smoke\t09\analysis_manifest.json `
  --require-tool `
  --question '请使用提供的数据清单实际计算dNBR变化候选，返回输出路径，并说明该样例及阈值的限制。'
```

命令行路径会被解析为绝对路径，再交给模型；程序不会把 RGB 自动变成多光谱、SAR、时序或点云。合成样例用于链路验证，不作为真实精度依据。

## 日志和成功的含义

每次启动在 `outputs/mcp-agent/<时间-随机标识>/` 下创建记录：

- `catalog.json`：真实发现的工具 Schema、能力资源和无法连接的服务。
- `agent_result.json`：最近一轮的回答、执行状态、工具事件、累计上下文及本轮调用证据。
- `invocations.json`：累计实际 MCP 调用、结构化结果或错误。
- `<服务名>.stderr.log`：服务诊断信息。
- `artifacts/`：算法实际生成的结果文件。

成功算法调用会校验输出 Schema、文件存在且非空，并记录 SHA256。只有框架已经实际取得结果的调用才计入 `successful_tool_calls`；模型在文字中声称“成功”不会增加这个数字。`completed` 表示模型结束了该轮，单独不代表检测成功；使用 `--require-tool` 后，没有真实成功调用会标记为 `unverified_no_successful_tool` 并以非零状态退出。

每轮默认最多 6 次工具尝试、10 轮 ReAct；错误输入和未注册工具也消耗尝试预算。工具只接受已发现的精确名字，不注册任意 Python 或 shell 执行工具。输出目录由执行器固定，模型不能更改。日志保留本机数据路径与分析结果，不保留 API 请求头或 Key，分享日志前按自己的数据保密要求处理。

为避免多个模型驻留显存，每次 MCP 调用独立启动并关闭服务，顺序执行；代价是多次推理要重复加载模型。默认 `--device auto`，可选 `cpu` 或 `cuda`；算法自身不支持的设备仍由原服务契约决定。发现工具时默认读取超时为 180 秒（部分服务需要先导入原生库），可用 `--startup-timeout` 修改；每次算法调用默认读取超时为 600 秒，可用 `--tool-timeout` 修改。

## 搭档如何分别接入

各人独立维护工具/MCP 服务，共用本 Agent 的客户端适配层。不要各自复制一份 Agent 主循环。工具参数可以不同，但要提供准确的 `inputSchema`、说明、错误语义和能力边界；跨模块要约定路径、坐标、有效区域与结果含义。

本项目布局内的服务在 `configs/agent/services.json` 增加服务目录名即可。MCP 工具名、参数、能力资源会动态发现，不需要改 Python 调度代码。

搭档的独立服务可以用标准的本地 stdio MCP 配置，例如新建 `configs/agent/teammate.local.json`：

```json
{
  "mcpServers": {
    "teammate-quality": {
      "command": "D:/TeammateTools/quality/.venv/Scripts/python.exe",
      "args": ["D:/TeammateTools/quality/server.py"],
      "cwd": "D:/TeammateTools/quality"
    }
  }
}
```

只使用搭档工具时用 `--config <该文件绝对路径>`；同时使用本项目算法时用 `--extra-config <该文件绝对路径>` 叠加配置，该参数可重复使用。服务名或工具名冲突会报错，不悄悄覆盖。这样各人可以分别维护配置文件，再由同一 Agent 加载。

一个配置中可登记多个服务；现有 `configs/mcp/servers.example.json` 也是可接受的标准结构，但其绝对路径要先按实际机器修改。`${PROJECT_ROOT}` 可用于相对本项目的配置模板。配置属于可信本机设置，不能由模型输出替换。

项目内算法默认遵循严格的 `rs_inference` 结果契约；标准外部配置默认接受 MCP 通用结构化或文本结果，不强求质量检查等工具生成 Mask。若外部工具也遵循本项目推理契约，可在其配置项添加 `"result_contract": "rs_inference"`，启用结果文件校验。通用 MCP 成功表示服务完成调用，不额外保证结果精度或文件证据。

`env` 中只填写服务确实需要的运行时设置，不复制 Agent 的 API Key。T13 的 MATLAB/图割路径需在服务配置或进程的 `RS_MATLAB_BIN`、`RS_IRG_GRAPHCUT_DIR` 中设置。当前客户端支持本机 stdio；远程 HTTP 服务不在本次接入范围。

最后共同验证“质量检查 → 配准 → 使用校正影像检测”这样的跨模块链路。仅把工具登记到配置中，不等同于已验证链路中数据传递、坐标对齐或调度策略。

## 第一轮真实 DeepSeek 选工具验收

先限定相同的两个候选工具（TinyCD建筑、MCI道路），给不同任务，检查模型是否选择正确功能。建筑和道路任务使用同一图对，仅验证按任务选工具，不比较模型优劣或图像精度。

在项目根目录的 CMD 中，一行执行：

```cmd
.\agent_runtime\.venv\Scripts\python.exe .\scripts\evaluate_agent_routing.py
```

发现两个工具后自动读取已保存的 Key；尚未配置时隐藏输入一次并保存。预期工具答案仅留在评分端，不进入 LLM 上下文；各用例不共享历史，防止“缺少T2”用例从前一个任务取得T2路径。

四个用例分别要求建筑检测、道路检测、只有RGB却要求SAR分析、缺少变化后影像。前两项应实际执行相应检测器并生成结果，后两项应说明缺项或不支持且不尝试算法。

结果保存在 `outputs/mcp-agent-routing/<运行ID>/summary.json` 及每个用例的 `agent_result.json`。`execution_passed` 检查实际工具调用或未调用；`strict_passed` 还要求没有参数/工具名错误或其他失败尝试。回答是否准确、拒绝理由是否合理仍须人工检查，不能仅凭没有工具调用就认定模型回答正确。

首次通过后可以添加 `--repeat 3`，重复检查稳定性。每个用例都会请求真实API，两个正常用例执行真实模型；单例最多8轮ReAct、4次工具尝试。模型/API运行失败会停止后续请求。只查看用例、不联网时加 `--list-cases`。

默认使用现有A/B图对，预检要求实际为256×256 RGB8 PNG。其他测试图用 `--image-before` 和 `--image-after` 指定。对齐是测试作者的输入假设，本测试不执行几何验证。

这只是两工具、四任务的小范围验收，尚不覆盖森林/SAR等真实数据的工具选择，也不证明同任务多模型择优能力。通过后再扩充任务、候选工具和独立数据。

### 扩展验收：五工具、十二用例

第一阶段通过后，可在 CMD 中一行执行：

```cmd
D:\AIProjects\Change-Agent\agent_runtime\.venv\Scripts\python.exe D:\AIProjects\Change-Agent\scripts\evaluate_agent_routing.py --suite expanded
```

候选包括 TinyCD 建筑、MCI 道路、ChangeFormer-DSIFN 混合地物二值变化、ForestChat 森林覆盖变化和 MambaSCD-SECOND 语义变化。所有用例看到相同的五工具目录，各用例使用独立历史，正确工具标签仅供评分，不提供给模型。

十二个用例包含原四项、混合地物/森林/语义三个新任务、建筑与道路两种改写问法，以及语义输入尺寸不足、无树种识别能力和双期尺寸/网格不一致三个拒绝用例。检查正确工具的同时，要求实际调用使用题目提供的影像路径；语义任务还要求生成前后地类图和转换图。自动检查通过后仍须人工检查回答事实、拒绝理由和结果限制。

混合地物使用 `RS-Dataset/mcp-smoke/t03` 的官方发布演示，森林使用 `t05` 已准备样例（按发布者流程离线缩放）；语义任务使用 `t04` 的原生512合成样例。原四项和改写问法仍复用当前建筑图对。所有样例的对齐都是输入假设，本验收不做配准检查、不评价模型精度；合成语义样例不代表真实地类任务的适用性。

可用 `--case forest` 等仅复跑指定用例，该参数可重复；候选目录仍保持五工具。`--list-cases` 只列用例，不读取 Key 或请求 API。该扩展并非全部18服务的自主调度验证，也不涉及同任务多模型择优。

### 全目录扩展：多光谱、SAR、时序与三维

`--suite full` 加载全部18个服务、20个工具，在同一候选目录中运行30个用例；`--suite multimodal` 同样加载全目录，只运行新增的18个用例。原来的 `basic`、`expanded` 保持各自候选范围，旧结果不自动外推到全目录。

```cmd
D:\AIProjects\Change-Agent\agent_runtime\.venv\Scripts\python.exe D:\AIProjects\Change-Agent\scripts\evaluate_agent_routing.py --suite full
```

新增覆盖：土地覆盖概率产品、在线时序监测、SAR淹没、光谱火烧迹地、多光谱/地形滑坡、建筑损毁、SAR一般变化、光学-SAR异构变化、多光谱城市变化、高光谱、历史断点、点云距离、类无关自动与点查询。新增拒绝用例包括无已有状态的递推更新、未经预处理的原始SAR、无建筑语义/体积工具的点云体积请求、RGB数据缺NIR/SWIR的光谱指数请求。

在线监测用例要求模型自主完成两次工具调用：历史初始化后，将返回的真实状态路径交给新增观测更新。评分检查调用顺序、两个清单路径、状态路径来源以及新旧版本路径不同，不在客户端写死调用顺序替代模型规划。单点查询使用清单内原始像素坐标及时间身份。

清单概览由程序读取现有输入JSON生成，只提供数据元信息；完整路径仍交给工具自身加载。期望工具名和期望调用序列仅供评分，不进入模型上下文。通过调用与状态交接检查后，仍需人工审核回答；不能因MCP调用成功就认定推断、因果或场景精度正确。

本轮非RGB样例多数是已声明的合成/受控数据；S-CCD使用作者公开农业点观测的适配资料。没有新增独立场景精度结论。T13依赖本机原MATLAB/工具箱/MEX，T17依赖已验证CloudCompare程序。缺环境、数据或协议发现失败会明确报错；算法失败或未执行不会计为通过。

例如复测新任务可用 `--suite full --case sar_general` 或 `--suite full --case online_monitor_chain`，候选目录仍是全部20个工具。全目录发现、原生程序冷启动和真实模型推理需要更长时间，API按实际请求计费。

中断后可用 `--resume <先前运行目录>` 续测。同一suite、同一模型与同一服务目录下，程序重新评分已有结果并核对全部已记录产物的SHA256，只复用仍严格通过的用例；失败/缺失/产物已变更的用例重新运行。汇总中标记 `resumed_from`、`reused_checkpoint`，不会将复用记录伪装成重新推理。应保持输入样例和服务配置不变；这不是跨数据版本的通用缓存。

`--network-retries 1` 可明确启用每次模型回复最多一次传输中断重试。它仅重试当前LLM请求，不在框架里重放已经执行的算法；超时、TLS证书错误和HTTP账户/模型错误不重试。默认0，以免隐式增加API请求。LLM再次选择调用工具仍属于新的可记录尝试，受原调用预算限制。

工具目录较大时，框架会在每次生成前再次提供本次输入路径与固定输出目录。清单概览保留数据/策略路径、存在性、序列数组字段等信息，并明确只是部分字段；完整内容仍由工具加载校验，概览未列出的字段不能直接认定为缺失。

## 在其他电脑安装

先按 `docs/github-delivery.md` 准备需要的算法环境、权重与原生程序，再安装独立 Agent 环境：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_mcp_agent.ps1
```

使用 `agent_runtime/uv.lock` 固定依赖，不更新原 Conda 环境。Lagent 从仓库 `lagent-main` 加载；Agent 不依赖 PyTorch。算法仍在各自的 `mcp_services/<服务>/.venv` 执行。

## 验证和边界

发现全部工具，无需 Key：

```powershell
& .\agent_runtime\.venv\Scripts\python.exe .\scripts\run_mcp_agent.py --list-tools
```

行为测试：

```powershell
& .\agent_runtime\.venv\Scripts\python.exe -m unittest discover -s tests/agent -p 'test_*.py' -v
```

完整本机执行链路（预设模型决策，真实 Lagent、真实 MCP、真实算法）：

```powershell
& .\agent_runtime\.venv\Scripts\python.exe .\scripts\validate_mcp_agent.py
```

脚本发现全部 18 个服务/20 个工具；通过 TinyCD 验证错误输入返回及修正后实际推理，通过 dNBR 验证清单式算法；另用明确标注的测试服务检查搭档类工具不输出 Mask 时的兼容性。该测试不请求 DeepSeek，不证明大模型自主选择正确，也不代表全部 18 个算法在本次重新推理。各算法原有验证记录仍适用。

真实 DeepSeek 自主选择与多步任务需使用你本机的 Key 另行验收。本次不包含完整质量闭环的调度策略、场景精度、模型择优收益和固定流程对照结论。

协议与模型调用参考：[MCP Python SDK v1 客户端](https://github.com/modelcontextprotocol/python-sdk/blob/v1.30.0/README.md)、[DeepSeek 工具调用说明](https://api-docs.deepseek.com/guides/tool_calls/)。本入口沿用原 Lagent 文本协议，未使用该页面的原生函数调用示例。

## 2026-12-05：建筑训练域候选扩展

默认配置新增TinyCD-WHU与ChangerEx-R18-S2Looking，现配置为20服务/22工具，任务类别仍为18项。`--services tinycd,tinycd_whu,changer_s2looking --list-tools` 可只发现三个建筑候选，不需要API Key。

本批已额外进行真实DeepSeek两例验收：用户明确指定WHU或S2Looking训练域、不提供工具名，LLM选择对应工具并实际成功执行。它证明明确领域指令下的工具选择与执行，不证明从原始影像自动判断最优模型。输入范围、合成样本标注、WHU三键兼容映射和精度缺口见 [建筑多数据域说明](building-domain-models.md)。

`scripts/validate_building_domain_agent.py` 是无Key的预设决策链路检查；`scripts/validate_building_domain_routing.py` 使用已有凭据做真实LLM验收，两者记录分开。

## 建筑变化证据复核

`--review-building` 使用本机 MCP 顺序执行影像画像、数据域匹配、模型路由和推理后检查。命令接受 `--dataset-id levir-mci` 或 `--dataset-id valaiscd` 等明确的数据集标识，无需 API Key。兼容尺寸、权重指纹和参考集分数满足条件时才自动选模型。无适用证据时留下人工复核记录。原 Lagent 也可按自然语言请求调用这些工具，使用凭据管理器中的已有 Key。 [复跑和真实调用记录](domain-review.md)

默认目录现包括场景 C 网格交接、预处理、备选检测、掩膜复核和统计。 [工具清单与本机验证](scene-tool-integration.md)

默认目录现包括场景 C 网格交接、预处理、备选检测、掩膜复核和统计。 [工具清单与本机验证](scene-tool-integration.md)
