# Windows 接收方部署与复验

交付范围为 53 项，覆盖 17 类任务。统一使用 scene-router 处理原始附件。T13 与 R057 均未开放，不安装 MATLAB，不设置 new_flood。无需登记独立建筑服务器。旧的 mcp.example.json 只用于独立 CLI 调试。

使用 Apple 芯片 Mac 时请按 [Mac 部署补充](MACOS.md) 准备原生环境。Windows x64 仍按本文核对 CloudCompare 2.13.2 和 M3C2 插件。

## 1. 准备代码、权重和运行环境

下例以 D:/Scene53 为根目录。RSPi 源码放在 RSPi，算法源码放在 source。project 是用户操作的项目，不能包含其他目录。private、work、agent 及程序目录只允许受信任的部署方维护。文件系统应支持中文路径和长路径。

1. 取得含本目录的 RSPi 代码。使用 Node 24、pnpm 11.25.0，在 RSPi 根目录执行 `pnpm install --frozen-lockfile` 和 `pnpm build`。以下命令均从此根目录启动。已完整构建的同版本可复用。
2. 取得 [固定版本算法源码](https://github.com/jqddd/rs-change-review-agent/tree/06ef4b05eec1023a373424852a7c8086d009af0c)。保留原始文件字节，避免自动转换换行符。源码与权重分别存放。
3. 按[权重校验](weights/README.md)解压到 weights。根下直接是 RS-Weight、Multi_change、algorithms 和校验清单。整包 SHA-256 为 `d416aa7701facb641ff10cdb7066bfead15725aa60ab33b9d369a9d43a7cc503`。使用支持 ZIP64 的工具，完整解压后再核对 22 份文件。权重包不含 Python、驱动、语言模型凭据或 CloudCompare。
4. 使用 Python 3.11 和 uv。已部署且版本匹配的解释器可直接复用，在模板中填绝对路径。以下为新目录示例。已有算法源码时，先核对提交，跳过 clone 和 checkout。

```powershell
$root = 'D:/Scene53'
$env:SCENE_SOURCE_ROOT = "$root/source"
git -c core.autocrlf=false clone --no-checkout https://github.com/jqddd/rs-change-review-agent.git "$root/source"
git -C "$root/source" -c core.autocrlf=false -c core.longpaths=true checkout --detach 06ef4b05eec1023a373424852a7c8086d009af0c
git -C "$root/source" rev-parse HEAD
foreach ($name in 'private','work','agent/extensions','project','envs') {
    New-Item -ItemType Directory -Force "$root/$name" | Out-Null
}
py -3.11 -m venv "$root/host"
$py = "$root/host/Scripts/python.exe"
& $py -m pip install -r mcp/scene-router/requirements.txt
Copy-Item mcp/scene-router/settings.example.json "$root/private/settings.json" -ErrorAction Stop -Confirm
Copy-Item mcp/scene-router/host.example.json "$root/private/host.json" -ErrorAction Stop -Confirm
```

[settings.example.json](settings.example.json) 列出 25 个内部服务的解释器映射。相同解释器可复用。按实际机器修改两个 JSON，先替换目录，再核对服务环境。以下命令仅为按模板创建缺失环境的示例。使用现有环境请先核对其依赖。独立环境各自遵循上游锁文件，先确认 Python 版本、CUDA 构建、磁盘余量和包索引可用。

```powershell
$settings = Get-Content "$root/private/settings.json" -Raw -Encoding UTF8 | ConvertFrom-Json
$paths = $settings.python_by_service.PSObject.Properties.Value | Sort-Object -Unique
foreach ($exe in $paths) {
    if (Test-Path -LiteralPath $exe) { continue }
    $envDir = Split-Path (Split-Path $exe -Parent) -Parent
    $service = Split-Path $envDir -Leaf
    $projectDir = "$root/source/mcp_services/$service"
    if (!(Test-Path "$projectDir/uv.lock")) { throw "Check service environment $service" }
    $env:UV_PROJECT_ENVIRONMENT = $envDir
    uv sync --project $projectDir --python 3.11 --frozen --no-install-project
    if ($LASTEXITCODE -ne 0) { throw "Installation failed for $service" }
}
Remove-Item Env:UV_PROJECT_ENVIRONMENT -ErrorAction SilentlyContinue
```

四个建筑服务复用其他服务的环境，见[对应表](SERVICES.md#建筑配置)。T17 的 M3C2 还要安装含相应插件的 CloudCompare，并核对 cloudcompare 路径。若只验收不涉及 M3C2 的子集，可去掉该字段，不能据此宣称全量验收通过。策略默认不批准。按[服务配置](SERVICES.md)审核内置策略以及 spectral、distance、optical_water 三项参数。未获准的产品不会执行。

## 2. 生成绑定并启动网页

```powershell
& $py -I -B -X utf8 mcp/scene-router/deployment.py --settings "$root/private/settings.json" --out "$root/private"
if ($LASTEXITCODE -ne 0) { throw 'Scene C deployment failed' }
# 在新的 PowerShell 中单独复测时也要设置源码路径。
$env:SCENE_SOURCE_ROOT = "$root/source"
Push-Location mcp/scene-router
& $py -B -X utf8 -m unittest discover -s tests -v
node --test tests/*.test.mjs
Pop-Location
$env:PI_CODING_AGENT_DIR = "$root/agent"
$env:RSPI_SCENE_HOST = "$root/private/host.json"
Copy-Item mcp/scene-router/web.mjs "$env:PI_CODING_AGENT_DIR/extensions/scene-router.ts" -Force
pnpm rspi --list-models
pnpm rspi web --host 127.0.0.1 --no-open
```

- 生成后检查私有 deployment.json 的 building_backends 为七项，services.json 包含 scene_review、不含 sar_flood。不要把内部 services.json 复制成 Pi 静态工具清单。使用[宿主模板](host.example.json)，保留 standardBuilding 为 false，项目绝对路径与网页打开的目录一致。升级时重建配置、更新扩展并开启新会话。
- 启动前按框架说明在独立 agent 目录配置可用语言模型。在同一个终端验证提供方及凭据。401 时核对启动进程环境和会话选择的提供方，避免把凭据写进仓库或日志。
- 在网页按时间顺序上传两张同地、可比且已对齐的真实建筑影像，提问“请对比两期影像，找出建筑物的变化，统计发生变化的像素和区域。我接受估计结果。”核对授权内容。模型应自行决定任务和合格后端。核对 route、inspect、detect、review、statistics 以及发布后的掩膜、有效区、叠加图和统计 JSON。缺少支持证据或图像质量不合格时应停止。
- 普通 256 窗口最多六个候选，合格的 1024 整幅窗口对应 ChangerEx-R18。图片边长本身不指定窗口。其他专业任务的日期、有效区与元数据要求见 [Web 日常接入](README.md#web-日常接入)。verified 仅表明执行与产物通过核验，精度需另行对照真值。
- 以下两节只用于已有的旧清单。第一次部署使用上方原始附件流程即可。

## 3. 兼容旧版清单及排障

以下操作仅用于兼容既有 approved 清单。新版日常附件流程见 [Web 日常接入](README.md#web-日常接入)，可在用户确认后自动生成清单。旧模式对 T03、T06、T07–T12、T14–T18 的专用输入，按本目录 [templates](templates/) 的示例及上游 agent_framework/scene_legacy.py 生成每组独立 JSON。替换所有占位符，使用真实的绝对路径。将清单和它引用的文件放到同一受控输入目录内，含策略文件。按实际引用重列 assets 并去重。先对资产、再对输入清单、最后对完整配置逐层计算 SHA-256。PowerShell 可用 `(Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash.ToLowerInvariant()`。宿主 approved 只登记已审核的配置路径和摘要，禁止让用户上传可执行配置。新增数据须单独审核，收到原始影像不会自动生成专业清单。

出现 services_unavailable 先读本次私有目录内各服务的 stderr 日志。legacy_execution_failed 查看 adaptive_result.json 的 reason。T18 若 SAM 没有生成查询掩膜，尝试同一对象的另一个可见点。候选可能不覆盖查询点。零候选只能证明程序返回结果，不能据此判定地表没有变化。不要用占位坐标、日期或测试网格替代真实元数据开展地理量算。

## 4. 旧版专用模板和运行环境

[templates](templates/) 内有18 份服务配置骨架。每个配置只绑定一种用途。后缀为 .example.json 的文件由部署者填写并核准，网页只上传与该配置对应的数据清单。模型按自然语言确定任务，算法还须符合清单、服务和权重约束。不要在同一上传文件摘要上登记互相冲突的配置，也不要把同一任务的多个候选堆在一条记录里。

| 模板文件前缀 | 输入与输出范围 | 检测服务和权重 |
|---|---|---|
| T03-irmad、T06-irmad、T15-irmad | 对齐的两期光谱数据、日期、波段、有效区与策略。去掉常量、冗余波段。仅作光谱变化候选，无地类语义 | multidomain light，无训练权重 |
| T06-dynamicworld | 两个时窗内的九波段 Dynamic World 概率、质量掩膜和策略。策略、概率、质量文件均用清单目录内的绝对路径，重算 policy_sha256 | dynamicworld_transition，无训练权重 |
| T08-floodvit | 两期灾前、一期灾后 SAR，按上游契约准备 VV/VH 和有效掩膜 | multidomain，R052 |
| T08-worldfloods | 两期光学 B02/B03/B04/B08 和有效掩膜 | multidomain，R056 |
| T09-prithvi | 单期 HLS 原生 512×512 六波段与有效掩膜，只标识烧毁候选，不代表新增火灾或烈度 | prithvi_burn，R061 |
| T17-c2c | 两期同一米制坐标系的 xyz_csv，确认配准误差、覆盖范围及阈值。结果为后期到前期的无符号最近距离 | multidomain light，无训练权重 |

### 旧版清单的接收方配置顺序

1. 使用上游固定版本。按各服务目录的 pyproject.toml 和 uv.lock 独立建环境，例如在上游 mcp_services/prithvi_burn 中执行 `uv sync --frozen --python 3.11`。R061 使用 TerraTorch 0.99.8、torch 2.6.0+cpu。R052 与 R056 复用 multidomain 服务，参考其锁定的 torch 2.1.2、einops 0.7.0。light 仅跳过模型路径适配，不会跳过清单、输入和资产核验。Dynamic World 使用原服务环境。
2. 按 [placement.csv](placement.csv) 放置文件。模板中的 `<source>` 是上游源码根，`<scene-router>` 为本服务目录，`<weights>` 为包含 RS-Weight 的权重根。各 python 占位符填对应绝对解释器。选择器和检测器须指向同一权重根。加权模板用上游 cross_scene/selector.py 与 RS_CHECKPOINT_ROOT 核验候选。special.py 在独立进程中加载上游服务并重定位模型目录，保留上游摘要校验，不写入算法仓库。
3. 使用固定源码 configs/registry/selection-contracts.json 中 A_IRMAD、R045、R052、R056、R061、R088 的签名与输入约束，结合对应算法 README 准备清单。模板里的样本资产行仅作结构示例，按真实文件替换、增删和重算摘要。文件内路径与资产白名单必须一致。使用 UTF-8 保存，先算资产和清单摘要，再算已批准配置摘要。
4. 根据第 3 节登记 approved。仅在有对应元数据与已核准资产时使用这些专用模板。普通 RGB 双图仍走 bind.py。T06 的普通双图、光谱清单和概率序列分别对应 BiFA、IR-MAD 和 Dynamic World。T08 仅保留三期 SAR 和光学水体模板。T09 保留双期 dNBR 示例。
5. 运行 route 与 run_legacy，核对 delivered、预期工具名、非空文件和结果网格。审批失败、输入不兼容、权重缺失或返回 needs_review 时停止，不用其他工具替代。T13 仍关闭。

### 权重获取

R052 使用上游 scripts/prepare_floodvit_checkpoint.py 的转换输出 floodvit_state_dict.pt，不能用官方原始 floodvit.pt 改名替代。已有合规转换件时不再转换。若从原件制备，按 algorithms/floodvit/checkpoint.json 核对原件，再在独立源码副本中运行上游脚本并要求 280 个张量严格加载、固定样例最大误差为零。R056 与 R061 直接使用登记版本，不额外下载基础模型。所有路径与 SHA-256 见 [权重表](weights/README.md)。
