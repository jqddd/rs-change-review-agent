# Lagent + MCP 统一 Agent 入口

这次复用仓库 `lagent-main` 中的 `ReAct`、`ReActProtocol`、`ActionExecutor` 和 `ActionReturn`，为已有 MCP 算法库增加客户端适配层。没有替换原网络实现，也不需要把各算法依赖安装到 Agent 环境中。

执行链路为：用户指令 → Lagent 将工具说明交给 DeepSeek → 模型输出工具名和 JSON 参数 → MCP 适配器校验参数 → 独立算法进程执行 → 结构化结果或错误返回 Lagent → 模型决定下一步或给出中文回答。

## 本机启动

当前机器的独立 Agent 环境位于 `agent_runtime/.venv`。在项目根目录的 PowerShell 执行：

```powershell
$env:PYTHONIOENCODING = 'utf-8'
& .\agent_runtime\.venv\Scripts\python.exe .\scripts\run_mcp_agent.py --services tinycd,mci_road
```

程序会先通过真实 MCP 协议发现工具，再让你隐藏输入 DeepSeek API Key；Key 只在内存中使用。也可以读取当前进程已有的 `DEEPSEEK_API_KEY`。不要把 Key 发到聊天、代码或配置文件中。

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

### 刊发原生网格的建筑变化估计

通过 DeepSeek 启动单窗建筑复核时，模型从客户原文提取意图和修正授权。收到临时超时或服务端短暂不可用时，意图请求最多重试一次。合同通过校验后，Lagent 根据实测工具结果在本地派发唯一允许的下一步。各步继续执行原有预算、输入检查和交付件校验。

普通单窗建筑变化筛查可选用 `configs/agent/native_grid.example.json` 配置。将模板中的解释器、发布源索引和父景缓存改为本机路径，并填写部署方已经核实的索引 SHA-256。核验解释器需包含 MCP、NumPy，以及 Pillow 或 Rasterio。读取 TIFF 父景需 Rasterio。通过 `--extra-config` 加载该配置，若用 `--services` 指定服务清单则加入 `native_grid`。几何服务需暴露 `alignment_inspect_with_local_motion`，并继续接入网格、质量、固定检测后端和报告服务。

工具以有序 T1、T2 的解码像素核对同一发布版次、同一父景框和同一窗口。收到可用影像且常规几何测量仅因图像相似性不足而无法判定时，单窗筛查可使用核验过的原始图块。局部或全局错位证据、来源核验失败、输入被修改及明确要求精配准的任务均无法通过该路径。交付的 JSON、Markdown 和交接清单会记录刊发网格依据及残余位置不确定性。清单同时保存模块七原始统计文件及其指纹。

符合已验证来源和固定模型组合的有限位移，可执行位置不确定性复核。适用组合为 FOTBCD 及其固定后端、S2Looking 与对应 SChanger，以及 LEVIR-CD+ 与对应 SChanger。需要发现当前 MCP 适配器中的 `*_position_probe`。同一检查点从真实父景裁取两期试验图对，执行零位移复现、八个方向及可信观测位移的复推。S2Looking 的名义试验半径为 8 像素，另两组首圈为 4 像素。没有发布误差数值上限时，长度大于 4 且在 8 像素以内的实测位移可追加一圈，追加半径为观测最大长度向上取整，并合并两圈分歧。精确移位、可信位移超限或父景覆盖不足时转人工。

进入模块六和七前，全窗稳定比例至少为 90%。初始预测有前景时，前景中至少 65% 稳定。`uncertainty.png` 用 1 标记预测分歧、试验覆盖缺口及原始局部位移证据框，面积分母仍为核验后的全窗。统计报告和交接清单保留试验范围、实际位移、每次掩膜及 SHA-256。试验范围无法用于保证配准精度。

法国固定模型的常规多视图复核在获得修正授权时保留初始前景。三个翻转视图在原网格上都判为变化时才补入该像素。清单分别记录投票候选、分歧图与最终选择，后两项可用于检查漏检和误报的取舍。经过位置稳定性试验的请求交付当时受检的掩膜。显式去斑若生成不同的候选，则在统计前转入复核。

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

单块建筑复核已有真实 DeepSeek、Lagent 和本机 MCP 的联合验收。模型提取任务授权，运行时根据实际工具结果约束可执行的下一步。七个模块的工具清单、固定样本与现场演示的区别、可复跑的命令见[跨数据集验收](../reports/building-dataset-acceptance/README.md)。原有分支及修复前后的对照见[链路回归报告](../reports/module-routing-repair/README.md)。

协议与模型调用参考：[MCP Python SDK v1 客户端](https://github.com/modelcontextprotocol/python-sdk/blob/v1.30.0/README.md)、[DeepSeek 工具调用说明](https://api-docs.deepseek.com/guides/tool_calls/)。本入口沿用原 Lagent 文本协议，未使用该页面的原生函数调用示例。
