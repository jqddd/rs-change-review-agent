# Windows 接收方部署与复验

适用于 RSPi 的 scene-c 和 scene-router。正式交付 17 类任务（T01–T12、T14–T18），沿用原编号。T13（IRG-McS）仅保留在上游源码和接口中，本次不注册该服务，无需安装 MATLAB、配套工具箱或 GraphCut。使用八域参考库。模型与受信任配置均保存在代码仓库之外，示例路径须替换。以下流程用于本机单用户项目。

## 1. 先核对接收内容

- RSPi 的 mcp/README.md 应有两行登记。确认本目录存在 web.mjs，tests 下包含 web.test.mjs、test_binding.py、test_publish.py 和 test_router.py。
- 按[建筑服务安装](../scene-c/README.md)和[七后端来源表](../scene-c/DEPLOYMENT.md)准备固定源码、外置服务、词表、归一化参数、BANDON 辅助文件。使用 Git 原始字节，Windows 解压必须支持 UTF-8 中文目录。不要把修改过换行符的启动脚本与原始摘要混用。
- 根据两个 weights 目录的清单放置文件，建筑 9 项及可选 WHU 1 项，跨场景 14 项。MCI 两处使用相同内容。现场路径必须与配置一致。专用服务需同时满足[注册表路径](README.md#专用任务的权重与配置)。按 SHA-256 验证所有文件。权重位置变更后重新生成绑定。
- 安装 Node 24 和 pnpm。在 RSPi 根目录执行 `pnpm install --frozen-lockfile`、`pnpm build`。本地已有完整缓存时可为安装追加 `--offline`。
- 两个封装可共用全新 Python 3.11 宿主环境。检测器、特征提取与统计按各自版本隔离。执行下列命令前先设置 SCENE_SOURCE_ROOT 为固定上游源码根目录。示例从 RSPi 根目录执行。

```powershell
py -3.11 -m venv ../host
$py = (Resolve-Path ../host/Scripts/python.exe).Path
& $py -m pip install -r mcp/scene-c/requirements.txt -r mcp/scene-router/requirements.txt
& $py -I -B -X utf8 -m unittest discover -s mcp/scene-c/tests -v
Push-Location mcp/scene-router
& $py -B -X utf8 -m unittest discover -s tests -v
node --test tests/*.test.mjs
Pop-Location
```

若精简版 Python 没有 pip，可用有 pip 的 Python 执行 `python -m pip --python $py install -r mcp/scene-c/requirements.txt -r mcp/scene-router/requirements.txt`。Windows 检测器环境应先用其独立解释器执行 `-I -B -c "import mcp,pywintypes"`。失败时在该环境正确安装 pywin32 并启用标准 site 初始化。只把第三方包目录加入搜索路径可能漏载 DLL 初始化。

## 2. 分开验证 CLI 和网页

1. 按 scene-c 的 prepare.py 说明为接收方的真实项目生成新配置。先审核样例来源、时序和允许的后端。按 scene-router 的 bind.py 说明生成一次性测试配置。用同一份问题文件和相同输入，避免重复编辑导致摘要变化。
2. CLI 验收可使用独立、仅本人可写的 PI_CODING_AGENT_DIR，把两个条目合并到该目录的 mcp.json。若使用项目 .pi/mcp.json，先确认项目受信任。未受信任时可能退出码为零而 servers 为空。执行 `pnpm rspi mcp list --json` 和 `pnpm rspi doctor`，检查两个服务均为 connected、工具数为 6 和 2、errors 为空。不要向常用全局环境写入一次性测试连接。
3. Web 使用另一个独立的 agent 目录。先按[服务生成说明](SERVICES.md)配置算法环境、受信策略、权重根和私有工作目录，生成 deployment.json 与 services.json。只静态登记 scene-c，按[网页安装步骤](README.md#web-日常接入)复制 web.mjs、设置 RSPI_SCENE_HOST、配置语言模型，再启动 Web。project 要与 prepare.py 指向同一目录。按服务分别设置 mci_road、mambascd_second、forest_change、multidomain 和 changeformer_dsifn 的解释器。只配置建筑服务无法完成非建筑调度。
4. 首先用同地、已对齐的原始双图按时间顺序上传并提问，确认回执和结果文件。第二次使用原始专业观测文件和必要的观测事实，核对本轮问题、附件摘要、识别的任务及结果。缺少元数据应有明确提示。CLI 的静态路由和 Web 的动态路由分别验收。没有交付回执、产物缺失或未调用目标服务时不能计为通过。

## 3. 兼容旧版清单及排障

以下操作仅用于兼容既有 approved 清单。新版日常附件流程见 [Web 日常接入](README.md#web-日常接入)，可在用户确认后自动生成清单。旧模式对 T03、T06、T07–T12、T14–T18 的专用输入，按本目录 [templates](templates/) 的示例及上游 agent_framework/scene_legacy.py 生成每组独立 JSON。替换所有占位符，使用真实的绝对路径。将清单和它引用的文件放到同一受控输入目录内，含策略文件。按实际引用重列 assets 并去重。先对资产、再对输入清单、最后对完整配置逐层计算 SHA-256。PowerShell 可用 `(Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash.ToLowerInvariant()`。宿主 approved 只登记已审核的配置路径和摘要，禁止让用户上传可执行配置。新增数据须单独审核，收到原始影像不会自动生成专业清单。

出现 services_unavailable 先读本次私有目录内各服务的 stderr 日志。legacy_execution_failed 查看 adaptive_result.json 的 reason。T18 若 SAM 没有生成查询掩膜，尝试同一对象的另一个可见点。候选可能不覆盖查询点。零候选只能证明程序返回结果，不能据此判定地表没有变化。不要用占位坐标、日期或测试网格替代真实元数据开展地理量算。

## 4. 旧版专用模板和运行环境

[templates](templates/) 内有原 11 份及新增 8 份服务配置骨架。每个配置只绑定一种用途。后缀为 .example.json 的文件由部署者填写并核准，网页只上传与该配置对应的数据清单。模型按自然语言确定任务，算法还须符合清单、服务和权重约束。不要在同一上传文件摘要上登记互相冲突的配置，也不要把同一任务的多个候选堆在一条记录里。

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
4. 根据第 3 节登记 approved。仅在有对应元数据与已核准资产时使用这些专用模板。普通 RGB 双图仍走 bind.py。T06 的普通双图、光谱清单和概率序列分别对应 BiFA、IR-MAD 和 Dynamic World。T08 双期功率比与 T09 双期 dNBR 示例仍独立保留。
5. 运行 route 与 run_legacy，核对 delivered、预期工具名、非空文件和结果网格。审批失败、输入不兼容、权重缺失或返回 needs_review 时停止，不用其他工具替代。T13 仍关闭。

### 权重获取

R052 使用上游 scripts/prepare_floodvit_checkpoint.py 的转换输出 floodvit_state_dict.pt，不能用官方原始 floodvit.pt 改名替代。已有合规转换件时不再转换。若从原件制备，按 algorithms/floodvit/checkpoint.json 核对原件，再在独立源码副本中运行上游脚本并要求 280 个张量严格加载、固定样例最大误差为零。R056 与 R061 直接使用登记版本，不额外下载基础模型。所有路径与 SHA-256 见 [权重表](weights/README.md)。
