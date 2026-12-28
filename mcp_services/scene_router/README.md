# RSPi 场景路由入口

**新上传优先用[宿主适配器](../../integrations/rspi/UPLOADS.md)**。一次请求只绑定一个明确任务和一种产品。T13 在本交付入口返回 `unavailable / task_not_released`。下方保留手动绑定方式供已有集成使用。升级时请把专业清单里的 `policy_profile`、监测状态里的 `arrays_path` 也列入 `assets` 并重新核准摘要。

道路、综合地物、语义地类、森林和耕地的双图请求可使用[跨场景绑定接口](../../integrations/rspi/README.md)。框架按请求提供原问题和已授权的两期文件。生成的专用配置直接向 Pi 暴露 `route` 与 `run_legacy`，不需要实验命令。下文介绍通用的手动配置方式。

上层为每个请求启动一个本地 stdio 进程，使用独立私有目录。它将同一条可信用户问题送给 Pi 和场景门面。RSPi 侧只登记一个 `scene_router`，使用原生 `tool_search` 发现工具。模型先调用 `route(task_id)`，由门面交叉检查所提 T01–T18 与原问题。只有 `routed` 可继续，`unavailable` 和 `needs_clarification` 均须停止。需求有歧义时用 `unknown` 并澄清后开启新请求。模型无法替换任务、输入路径或授权。

## 无资产接线验证

在本仓库根目录准备 Python 3.11 环境，复用 [scene_review 锁](../scene_review/uv.lock)。以下准备命令在部署方已有软件来源或依赖缓存的环境中执行。

```powershell
$root = (Get-Location).Path
uv sync --frozen --no-build --project mcp_services/scene_review --python 3.11
$python = (Resolve-Path 'mcp_services/scene_review/.venv/Scripts/python.exe').Path
```

保留以上变量，在 Windows PowerShell 创建一个试用请求及 RSPi 配置。把 `$prompt` 原文传给 Pi，并让该 RSPi 会话使用生成的 `mcp.json`。

```powershell
$requestDir = Join-Path ([IO.Path]::GetTempPath()) ('scene-router-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $requestDir | Out-Null
$question = Join-Path $requestDir 'question.txt'
$prompt = '请检测两期影像的建筑变化'
$utf8 = [Text.UTF8Encoding]::new($false)
[IO.File]::WriteAllText($question, $prompt, $utf8)
$questionSha = (Get-FileHash -LiteralPath $question -Algorithm SHA256).Hash.ToLowerInvariant()
$router = @{
    command = $python
    args = @('-B', '-m', 'mcp_services.scene_router.server', '--question-file', $question, '--question-sha256', $questionSha)
    cwd = $root
    exposure = 'deferred'
    timeout = 900
}
$mcp = Join-Path $requestDir 'mcp.json'
$config = @{autoEnableCodemode = $false; mcpServers = @{scene_router = $router}}
[IO.File]::WriteAllText($mcp, ($config | ConvertTo-Json -Depth 6), $utf8)
$mcp
```

用原生 `tool_search` 找到 `mcp__scene_router__route`，提交 `task_id=T01`，预期 `status=unavailable`、`reason=scene_c_job_unavailable`。试用无需 Job、旧配置、影像或模型权重。

## 启用已批准的任务

- **问题**。`--question-file` 传绝对本地路径，`--question-sha256` 传部署方核准的原始 UTF-8 字节摘要，包含文件已有的 BOM。实际接入应从独立批准记录读取摘要。
- **T01**。用 [Scene C 作业准备流程](../../docs/scene-c-job.md) 生成私有 Job，添加 `--job <绝对路径> --job-binding-sha256 <核准绑定>`。绑定是对 ASCII 字符串 `问句原始SHA256:Job原始SHA256` 作 SHA-256，两段是小写十六进制，共 129 字节，无换行。部署方先确认真实用户要求，再独立批准该绑定。默认准备 `strict`，用户明确允许估计时才准备 `estimate_allowed`。题面出现估计、近似等话题却无明确无条件同意，或含拒绝、反悔与严格要求时，门面会拦截估计作业。中性题面沿用已核准许可。文本匹配是冲突检查，用户授权由部署方核实。只有 `route` 实际选 T01 且核对绑定、授权一致后才打开 Job。
- **T02 至 T12、T14 至 T18**。在准备好所需服务后添加 `--legacy-config <绝对路径> --legacy-sha256 <独立核准的配置摘要>`。受信 UTF-8 JSON 顶层包含 `question_sha256`、`work_root`、`services` 和 `targets`。`work_root` 是现有私有绝对目录。每个任务最多一个条目，包含 `task_id`、`operation`、`requirement`、获准服务名列表 `services` 以及 `inputs`，输入按任务使用有序 `before`/`after` 或 `manifest` 等角色，每项都是 `{path, sha256}`。清单引用的资产也要经 `assets` 绑定。`run_legacy` 按该任务预先核准的 `operation` 和 `requirement` 执行，只接受可选 `priority`。无偏好时传 `{}`，默认 `balanced`。改变操作、要求或子任务需要重新核准和绑定新请求。任务需要的实际服务、输入、环境与权重都就绪后才能运行。任务表覆盖 18 类，当前部署能力由每项批准及服务可用性决定。

T01 的可用动作与 [原 Scene C MCP](../scene_c/README.md) 一致，原入口及其 `--sha256` 参数继续支持。门面运行时保留短状态码，部署方核对 Job 私有 `result.json` 或 `result.failed.json` 以及绑定的掩膜和统计。旧任务在获准目录下生成 `legacy-*` 私有运行目录与 `handoff.json`，模型只收到脱敏状态与允许发布的计数。缺部署、缺批准、需澄清、取消和未完成须按实际回执报告。只有交付回执明确测得 0 时才可报告零变化。
