# 准备一个本地 Scene C Job

从仓库根目录用 Python 3.11 执行。准备器读取有序双期影像和已批准的本地配置，校验文件摘要并绑定请求。它在新目录内写入 `job.json`，指定 `--mcp` 时写入 `mcp.json`，最后写入 `job.sha256`。运行器独占创建其下的 `run` 子目录。重试请使用新目录，并指定新的 `--attempt`。在 POSIX 上准备目录以 0700 创建。在 Windows 上请使用仅授权用户可访问的父目录，作业继承其 ACL。

## 可选的建筑变化模型选择

在独立核准的来源登记 JSON 中加入 `"adaptive_backends": ["tinycd", "tinycd_whu"]`，重新核准登记摘要并生成新 Job。示例要求两套服务和对应的 LEVIR、WHU 权重都已部署。不能从用户提示、文件名或模型参数补写登记。省略该字段沿用同域选择。固定对照入口始终使用原有同域规则。

通过 RSPi 的 Scene C 或场景路由 MCP 调用时，先执行 inspect 和 geometry。以 geometry 回执的 backends 为最终可选列表。严格整窗核验通过后，可在批准范围内选择跨域 TinyCD。授权估计只允许同域模型。SChanger 和 HybridSiam-CD 沿用同域适配。若没有合格候选，系统返回诊断。

队友的 T01 筛选器核对 TinyCD 注册表和部署权重。Agent 根据两期特征、同域标记和可用的历史评价选择一个 backend 调用 detect。reference 为空表示缺少符合条件的历史评价。中继若自行过滤字段，须保留 geometry 的 features 和 candidates。跨域交付标记 same_domain=false，检测精度未经该来源验证。每次尝试只检测一次，复核和统计仍绑定同一掩膜。此入口不启动第二个 Lagent 会话。

## 准备锁定环境

从仓库根目录执行。准备器、固定诊断入口和 MCP 门面共用 `mcp_services/scene_review/pyproject.toml` 与同目录的 `uv.lock` 锁定的 Python 3.11 环境。锁定环境包含门面预载的 SciPy、scikit-image、Shapely，以及 Windows 使用的 `pywin32`。

```powershell
uv sync --frozen --no-build --project mcp_services/scene_review --python 3.11
$scenePython = uv run --no-sync --project mcp_services/scene_review python -c "import sys; print(sys.executable)"
```

## 从干净检出验证缺来源诊断

以下 PowerShell 示例创建两张 16×16 自造 PNG 和一个只含两个空对象的本地部署配置。示例仅触发缺来源登记诊断，整个检查无需模型或下游服务。

```powershell
$demo = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) ("scene-c-demo-" + [guid]::NewGuid().ToString("N")))
$demoDir = $demo.FullName
& $scenePython -B -c "from pathlib import Path; from PIL import Image; import sys; root = Path(sys.argv[1]); Image.new('RGB', (16, 16), 'white').save(root / 'before.png'); Image.new('RGB', (16, 16), 'black').save(root / 'after.png')" $demoDir
$deployment = Join-Path $demoDir 'deployment.json'
Set-Content -LiteralPath $deployment -Encoding ascii -Value '{"services":{},"backends":{}}'
$deploymentPin = (Get-FileHash -LiteralPath $deployment -Algorithm SHA256).Hash.ToLowerInvariant()
$prepared = & $scenePython -B -m scripts.scene_c_prepare --deployment $deployment --deployment-sha256 $deploymentPin --request-id offline-demo --before (Join-Path $demoDir 'before.png') --after (Join-Path $demoDir 'after.png') --target 0 0 16 16 --intent strict --output (Join-Path $demoDir 'job') --mcp | ConvertFrom-Json
& $scenePython -B -m agent_framework.scene_runtime --job $prepared.job --sha256 $prepared.sha256
$LASTEXITCODE
```

预期业务结果为 `diagnosis`，原因为 `source_registration_missing`，运行器退出码为 **1**，`job/run/mcp-calls` 为空。退出 **0** 表示已交付，**2** 表示技术故障或运行未完成。固定入口和 MCP 入口各需要一份新 Job，因为运行目录只创建一次。

## 框架接包时复验六个动作

完成上面的固定入口演示后，从同一发行树根目录粘贴下面这段命令。它复用两张自造 PNG、空部署配置和同一锁定解释器，为 MCP 入口另外准备一个新 Job。固定入口和 MCP 入口各用自己的作业目录，运行器会独占创建 `run`。

示例的批准摘要取自本轮本机生成的合成 Job。真实接包时用部署方经受信渠道核准的 Job SHA-256，并与文件实算值、`job.sha256` 和准备器回执核对。`mcp.json` 是本次生成的本机受信模板，核查唯一服务器、解释器、工作目录、入口参数和摘要。下方用已知本机模块构造 stdio 命令，外来 JSON 中的命令不参与启动。

```powershell
$mcpFolder = Join-Path $demoDir ('mcp-job-' + [guid]::NewGuid().ToString('N'))
$mcpPrepared = & $scenePython -B -E -s -m scripts.scene_c_prepare --deployment $deployment --deployment-sha256 $deploymentPin --request-id offline-mcp-demo --before (Join-Path $demoDir 'before.png') --after (Join-Path $demoDir 'after.png') --target 0 0 16 16 --intent strict --output $mcpFolder --mcp | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw 'Scene C MCP Job preparation failed' }
$approvedJobPin = $mcpPrepared.sha256
@'
import asyncio, hashlib, json, sys
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

def require(ok, reason):
    if not ok:
        raise SystemExit(reason)

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

job, pin = Path(sys.argv[1]).resolve(strict=True), sys.argv[2]
folder, root = job.parent, Path.cwd().resolve()
require(hashlib.sha256(job.read_bytes()).hexdigest() == pin ==
        (folder / 'job.sha256').read_text(encoding='ascii').strip(), 'Unapproved Job SHA-256')
template = read(folder / 'mcp.json')
require(set(template['mcpServers']) == {'scene_c'} and template['autoEnableCodemode'] is False,
        'Unexpected MCP template server')
entry = template['mcpServers']['scene_c']
command = ['-B', '-m', 'mcp_services.scene_c.server', '--job', str(job), '--sha256', pin]
require(Path(entry['command']).absolute() == Path(sys.executable).absolute()
        and Path(entry['cwd']).resolve() == root and entry['args'] == command, 'Unexpected local MCP command')
require(entry['env'] == {'PYTHONUTF8': '1', 'PYTHONDONTWRITEBYTECODE': '1'}, 'Unexpected demo environment')
require(not (folder / 'run').exists(), 'MCP Job must be unused')

async def inspect():
    params = StdioServerParameters(command=sys.executable, args=['-E', '-s', *command], cwd=root)
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            names = sorted(tool.name for tool in (await session.list_tools()).tools)
            require(names == ['detect', 'diagnose', 'geometry', 'inspect', 'review', 'statistics'],
                    'Unexpected Scene C actions')
            reply = await session.call_tool('inspect', {})
            data = reply.structuredContent or {}
            require(not reply.isError and data.get('outcome') == 'diagnosis'
                    and data.get('reason') == 'source_registration_missing', 'Unexpected inspect result')
    result = read(folder / 'run' / 'result.json')
    require(result['tool_calls'] == 0 and result['public_delivery'] is False
            and all(result.get(key) is None for key in ('mask', 'report', 'changed_pixels', 'valid_pixels', 'region_count'))
            and not (folder / 'run' / 'job' / 'customer-delivery').exists(), 'Unexpected downstream output')
    print(json.dumps({'actions': names, 'outcome': 'diagnosis', 'reason': data['reason'],
                      'tool_calls': 0, 'public_delivery': False}))

asyncio.run(asyncio.wait_for(inspect(), timeout=60))
'@ | & $scenePython -B -E -s -X utf8 - $mcpPrepared.job $approvedJobPin
if ($LASTEXITCODE -ne 0) { throw 'Scene C MCP discovery or diagnosis failed' }
```

成功时会列出六个动作，`inspect` 返回 `source_registration_missing`，下游服务调用为 0，且无掩膜、建筑统计或发布。RSPi/Pi 的已验入口使用同一个本机 `scene_c` 门面和批准的 Job。框架宿主保管模板、真实路径与摘要，API 密钥留在框架的凭据配置中。模型侧只接收动作与业务参数。

## 配置真实本地 Job

在相同命令中提供本地部署文件及其**独立已批准**的 SHA-256，并替换真实图像和目标。 `--target X Y W H` 使用左上角为原点的零基像素坐标。真实 M5 后端接收有序双期的 256×256 原生 RGB 目标窗。 `--intent` 取 `strict` 或已获批准的 `estimate_allowed`，估计仍受运行态的来源、几何及支持范围门控。 `--before` 和 `--after` 对应时序，运行器再次核验字节。

部署文件的顶层字段为 `services` 和 `backends`。服务使用已有本机 MCP stdio 入口。

| 对象 | 字段和要求 |
| --- | --- |
| `services[alias]` 必填 | `command` 为本机绝对可执行文件路径，`args` 为字符串数组，最后一个元素是绝对本机 `.py` 入口。 `command_sha256` 和 `entry_sha256` 分别绑定这两个已批准文件 |
| `services[alias]` 可选 | `cwd` 为已存在的绝对本机目录，`tools` 为该别名允许的工具名数组，`env` 为运行器允许的字符串环境配置 |
| `backends[alias]` 必填 | `domain`、`checkpoint`、`checkpoint_sha256`、`tool`。别名和工具须与同名 `services` 项及程序内允许列表一致。 `checkpoint` 为已部署权重的绝对本机路径，必须与服务加载的文件一致 |

可用的服务别名为 `scene_review`、`quality_registration`、`change_review`、`tinycd`、`tinycd_whu`、`schanger`、`fotbcd_hybridsiam`。部署者按实际链路批准工具，固定入口要求来源域有唯一合格后端。TinyCD 可显式配置 `RS_WEIGHT_PATH`，FOTBCD 使用 `FOTBCD_WEIGHTS`，SChanger 以 `SCHANGER_HOME` 和该域的固定权重文件名定位。

### S2Looking 最小部署的工具合同

已核验的 S2Looking 授权估计链路需要以下三个服务和七个工具。部署时可将这些精确名称填入对应服务的 `tools` 数组，并将检测工具填入 `backends.schanger.tool`。请求在前置阶段停止时，后续工具可能不会被调用。

| 服务别名 | 工具名 | 调用职责 |
| --- | --- | --- |
| `scene_review` | `rs_inspect_pair_grid` | M1 读取双期影像的网格与元数据，供输入检查核对 |
| `scene_review` | `rs_check_image_quality` | M2 测量全支持目标窗的影像质量 |
| `quality_registration` | `alignment_inspect_with_local_motion` | M3 提供局部运动与相位几何证据 |
| `quality_registration` | `alignment_verify_rigid` | M3 提供独立的刚性配准核验 |
| `schanger` | `schanger_detect_building_change` | M5 生成 S2Looking 的二值建筑变化候选掩膜 |
| `scene_review` | `rs_review_change_mask` | M6 按支持范围复核候选掩膜 |
| `scene_review` | `rs_summarize_change_statistics` | M7 统计支持范围内的变化像素与连通区域 |

这套链路固定使用表中的别名和工具名。更换服务实现时，要保持工具名称、输入参数和回执语义相容，并重新核验和批准部署。更换 M5 后端时须有同域部署证据。当前 S2Looking 配置已核验的 M5 是 `schanger`，其他域按对应后端合同选配。

部署者可从发行树核对白名单与适配器调用，三个 stdio 工具服务的可执行入口由部署方从已批准的外置实现提供。`scene_review` 的锁定环境定义在发行树内。 [服务白名单](../agent_framework/scene_transport.py) · [M1/M2](../agent_framework/scene_probe.py) · [M3](../agent_framework/scene_measurement.py) · [M5](../agent_framework/scene_detector.py) · [M6/M7](../agent_framework/scene_reporting.py) · [锁定环境](../mcp_services/scene_review/uv.lock)

| 后端别名 | 对应域 | 批准的检测工具 |
| --- | --- | --- |
| `tinycd` | `levir` | `rs_tinycd_detect_buildings` |
| `tinycd_whu` | `whu`，按本地已核查的部署启用 | `rs_tinycd_whu_detect_buildings` |
| `schanger` | `s2looking` | `schanger_detect_building_change` |
| `fotbcd_hybridsiam` | `fotbcd` | `fotbcd_detect_building_change` |

SChanger 旧服务在 `SCHANGER_HOME` 下使用 `schanger_small_s2looking.pth` 处理 `s2looking`，使用 `schanger_small_levir_plus.pth` 处理 `levir-cd+`。后者需要旧服务的 `schanger_levirplus_detect_building_change`，当前 Scene C 白名单只批准 S2Looking 工具。配置 Scene C 的 `schanger` 时请使用 `s2looking` 及对应权重。

外置服务必须预装依赖并经部署者核对。服务配置只支持本地 stdio，路径环境项须使用存在的绝对本机路径。 `env` 允许 `PYTHONPATH`、`PYTHONIOENCODING`、`PYTHONDONTWRITEBYTECODE`、`PYTHONUNBUFFERED`、`RS_DEVICE`、`RS_NUM_THREADS`、`RS_WEIGHT_PATH`、`OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`SCHANGER_HOME`、`FOTBCD_SOURCE`、`FOTBCD_WEIGHTS`。运行器分配临时路径和 S2/FOT 的私有输出目录，配置中的旧输出根会被拒绝。部署文件、作业和模板应留在本地受信目录，字段和命令参数都应避免含密钥。

下面三个参数一起使用时会加载独立审查的来源记录。

```text
--manifest REVIEWED_REQUEST_MANIFEST --registration REVIEWED_REGISTRATION.json --registration-sha256 APPROVED_REGISTRATION_SHA256
```

记录绑定 `id`、`target`、`intent`、`declared_source`、`before_sha256`、`after_sha256` 和请求清单文件的 `manifest_sha256`。记录还包含审查方给出的 `source`、`source_conflict`、`same_parent`、`temporal_pair`、`published_grid_comparable`。准备器原样带入记录，文件哈希用于绑定已审证据。 `--declared-source` 是请求方声明，运行器使用独立记录来核实来源。缺记录时 `registration` 为 `null`。同时未提供清单时，`manifest_sha256` 是作业 `request` 去除本字段后按 Python `json.dumps(ensure_ascii=False, sort_keys=True)` 格式序列化、追加换行并以 UTF-8 编码所得的 SHA-256。该值只是本地有序请求标识。

来源登记在上述七个绑定字段之外，还须有审核方填写的非空 `source` 字符串，以及 `source_conflict`、`same_parent`、`temporal_pair`、`published_grid_comparable` 四个 JSON 布尔值。通过来源检查要求 `source_conflict=false`、`same_parent=true`、`temporal_pair=true`，且请求的 `declared_source` 为 `null` 或与 `source` 相同。`published_grid_comparable` 参与几何裁决，值为 `true` 仍需通过几何测量和意图授权等门槛。接口没有更多必填字段，其他已审元数据可原样保留。`snapshots` 由运行器生成。 [准备器](../scripts/scene_c_prepare.py) · [请求绑定](../agent_framework/scene_runtime.py) · [来源及几何门控](../agent_framework/scene_session.py)

## MCP 入口

生成的模板沿用准备器使用的解释器。MCP 门面在握手前从上述锁定环境加载科学计算依赖，并从仓库加载 `algorithms.change_statistics.spatial` 模块，即使部署配置为空也需要这些依赖。

`--mcp` 生成的模板只启动当前 Job 的 `scene_c` 门面。部署者应核对 Job 文件摘要，经受信渠道批准，给本机 MCP 客户端使用模板。优先使用自带依赖的隔离环境。曾在 Windows 上观察到，嵌套 Pi 调用的旧 SChanger 从本机 Python 3.12.4 用户 site 加载 Torch，缺少 `APPDATA` 时握手失败。只在受信本地门面的 `mcpServers.scene_c.env` 中补上本地 `APPDATA` 后，握手恢复。模板默认保持最小环境，`APPDATA` 由需要这一兼容设置的部署者手工配置。

| 动作 | 参数 |
| --- | --- |
| `inspect` | `{}` |
| `geometry` | `{}` |
| `detect` | `{"backend":"tinycd"}`，别名须来自本次返回的可用后端 |
| `review` | `{}` |
| `statistics` | `{"questions":{"building":["pixels","regions"]}}` |
| `diagnose` | `{}` |

动作沿用状态机允许的当前步骤。路径、来源、摘要、授权和工具配置都由宿主作业绑定。 `--assist-statistics` 启用状态机已有的统计参数辅助，缺省关闭。
