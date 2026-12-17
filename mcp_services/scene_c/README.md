# Scene C MCP stdio

本页描述固定作业模式。连续接收网页附件请使用[动态作业模式](../../docs/scene-c-web.md)，不要把已消费的固定作业作为网页启动参数。

从[作业准备和标准 SDK 验证](../../docs/scene-c-job.md)开始。在仓库根目录用部署批准的 Python 3.11 环境启动。每个进程只打开一份作业。运行时校验作业 SHA-256 和来源、服务、权重及工作目录绑定。输入适配器的原生栅格库在 stdio 工作线程启动前初始化。

```powershell
python -B -m mcp_services.scene_c.server --job <absolute-job.json> --sha256 <approved-sha256>
```

| 工具 | 参数和适用条件 |
|---|---|
| `inspect` | 无参数。首先检查已绑定输入、支持范围和质量 |
| `geometry` | 无参数。输入检查成功后核实几何条件 |
| `detect` | `backend` 必须是本次几何检查后可用的后端 |
| `review` | 无参数。核验检测得到的当前掩膜 |
| `statistics` | 对当前候选统计，推荐传入 `{"questions":{"building":["pixels","regions"]}}` |
| `diagnose` | 无参数。立即终止本次尝试。只在决定放弃剩余工作时调用 |

请等到当前回执返回后，再决定是否发出依赖它的下一次动作。不要在同一轮向同一作业同时提交业务检查和 `diagnose`。诊断已经终止流程时，保留第一条原因，不要用后来的 `attempt_finished` 覆盖它。

检测后可以先复核或先统计。两项证据都通过后，完成后一项的动作可触发发布。`statistics_ready` 只表示已取得统计。**只有 `public_delivery=true` 且宿主工件核对成功，才可声称交付。**

统计问题可省略或传空值。默认由调用方依据错误码修正问题，在同一会话重试统计即可。作业中显式启用 `assist_statistics` 后，宿主可以补齐缺失或结构不完整的统计请求。结构合法但内容不受支持的问题仍由调用方处理。动作原始参数、补建记录和私有结果留在作业目录。详见[交付范围与原因对照](../../docs/scene-c.md)。

Pi 的 `mcpServers` 只登记 `scene_c`，使用本机 stdio、`exposure: "deferred"`、`autoEnableCodemode: false`。在该版本中，单个 MCP 请求的 `timeout: 300` 表示 300 秒。Pi 驱动的整体超时另计，须覆盖发现和全部获准动作。`env` 可带字符串形式的 `OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`OPENBLAS_NUM_THREADS` 和 `PYTHONUTF8`。认证密钥不由 MCP 配置传入。

响应公开业务状态、短错误码、有资格的后端和已核定的数值。资格、实际发布、统计区域阈值和小斑计数独立保留。未通过接口的异常用固定错误码返回。原始回执、路径与摘要留在宿主。
