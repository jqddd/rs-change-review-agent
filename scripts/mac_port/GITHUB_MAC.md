# 在 Apple 芯片 Mac 上运行 Change-Agent

这个分支提供项目运行代码、Mac 环境配置和按需下载工具。Mac 直接从权重作者或发布方获取文件并核对 SHA-256。个人的训练产物、测试清单、历史缓存与大规模数据集需要单独保留。请遵守各上游项目、权重和数据集的许可。

## 先运行基础检测

原生终端运行 `uname -m` 应显示 `arm64`。需要 Git 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。以下命令从一个没有同名项目的目录开始。已经克隆时进入仓库顶层，跳过前两行。

~~~sh
git clone --single-branch --branch codex/mac-m5-migration https://github.com/jqddd/rs-change-review-agent.git Change-Agent-Mac
cd Change-Agent-Mac
uv run --no-project --python 3.11 scripts/mac_port/mac.py setup
uv run --no-project --python 3.11 scripts/mac_port/mac.py list
~~~

首次 setup 创建独立的 Python 3.11 环境，下载 TinyCD 的 LEVIR-CD 和 WHU-CD 权重，两份约 2.6 MB。Python、PyTorch 和其他依赖另计。已校验的文件会复用，同名但散列不符的文件不会覆盖。安装包固定清单在 scripts/mac_port/locks，环境和服务配置在 work/mac-arm64。默认启用 tinycd、tinycd_whu、scene_review 和 domain_review 四个服务。测试只在本机处理仓库已有的 Multi_change/demo_images/A.png 与 B.png。

- setup 完成后应看到两次检查和两次真实检测都生成了经过校验的工件。查看 outputs/mac-check 下最新目录。单独复测用 `uv run --no-project --python 3.11 scripts/mac_port/mac.py check`。
- 初始四个服务应列出 24 个工具，发现错误应为 0。服务发现只能说明接口可连接，每个可选算法仍需在匹配的输入上单独验证。图像检查和 M3 测试使用 scene_review 环境，Agent 调度测试使用 agent_runtime 环境。
- 执行这些步骤不需要 DeepSeek Key。只有计划使用在线模型且确认外发范围时才运行 `uv run --no-project --python 3.11 scripts/mac_port/mac.py agent --services tinycd,scene_review`。需要时在终端隐藏输入，避免把密钥写进源码或聊天。
- 项目沿用 CPU 优先方案。Windows 虚拟环境、CUDA 包、MATLAB 的 Windows MEX 和 Windows CloudCompare 不能直接在 Mac 运行。IRG-McS 和 M3C2 暂不加入 Mac 配置。Apple 芯片的依赖解析已做过预检，实际执行能力检查以本机日志为准。

## 按实际任务增加模型

先查看清单，然后安装要用的服务并单独取回权重。例如增加道路和 SNUNet。

~~~sh
uv run --no-project --python 3.11 scripts/mac_port/assets.py list
uv run --no-project --python 3.11 scripts/mac_port/mac.py setup mci_road snunet
uv run --no-project --python 3.11 scripts/mac_port/mac.py weights mci_road snunet
uv run --no-project --python 3.11 scripts/mac_port/mac.py list
~~~

| 类别 | 下载名 | 说明 |
|---|---|---|
| 建筑物 | core、snunet、bit、changeformer_levir、ddpm_cd、changer_s2looking | core 包括两份 TinyCD。snunet 取 LEVIR C16。ddpm_cd 包括扩散模型和检测头。Changer 还需单独转换。 |
| 道路、混合地物与语义 | mci_road、changeformer_dsifn、bifa_sysu、bifa_dsifn、bifa_clcd、mambascd_second | BiFA 对应 multidomain 服务。ChangeFormer 下载发布包后只提取经校验的模型成员。 |
| 植被、灾害、多光谱 | forest_change、bbunet、changeos、fc_siam_diff、worldfloods、floodvit、prithvi_burn | WorldFloods 和 FloodViT 对应 multidomain 服务。先安装相应服务环境，再转换权重。 |
| 通用候选与几何实验 | anychange、m3_features、loretta | m3_features 是 XFeat 和 LoFTR 文件，需另行准备相应 Kornia 环境。loretta 是离线实验，不会替换在线 M3。 |

`assets.py check core` 只核对已有的源文件。`assets.py fetch 名称` 只下载并核验源文件，LoRetta 和 CARGO 代码归档会额外解压。mac.py weights 还可调用项目现有的 SNUNet C16、BBUnet 或 FloodViT 转换脚本。不要把上游训练包直接改名作为部署权重。需要转换的文件须用相应环境校验，转换后的文件可能受 PyTorch 版本影响。

Google Drive 等发布源偶尔会要求登录或人工下载。若 BIT、BBUnet 或 Changer 返回网页，工具会拒收。可通过 [BIT 发布页](https://drive.google.com/file/d/1IVdF5a3e1_7DiSndtMkhpZuCSgDLLFcg/view)、[BBUnet 发布目录](https://drive.google.com/drive/folders/1351hEZeY2T67aGhD-ONNyLN8Cq0cAfzX) 或 [Changer 发布页](https://drive.google.com/file/d/1yR-ORxgj7Hjm-J83Htv0rQiNc6w8x1Gs/view) 手动下载到 assets.py list 给出的目标路径，再执行原命令。Changer 的旧格式文件在确认可信、SHA-256 通过后方可用以下转换器，它会读取原始序列化对象。

~~~sh
uv run --no-project --python 3.11 scripts/mac_port/mac.py setup changer_s2looking
uv run --no-project --python 3.11 scripts/mac_port/mac.py weights changer_s2looking
work/mac-arm64/envs/changer_s2looking/bin/python scripts/prepare_changer_checkpoint.py --source RS-Weight/changer_s2looking/source.pth
~~~

经典方法不一定需要权重。部分旧版或未核准模型不在下载清单中。不要根据名称推断上游文件相互兼容。

## 继续 LoRetta + CARGO 实验

~~~sh
uv run --no-project --python 3.11 scripts/mac_port/mac.py setup loretta
~~~

此命令额外获取 [LoRetta 源码](https://github.com/yusiwei77-star/LoRetta/tree/9815734d6c4e191ba1f9ca0a4eb7889771e2787f)、[LoRetta 权重](https://huggingface.co/BRoss123/LoRetta/blob/3d1e01f829294ec48810b724b2116cf066e535d1/loretta.pth)及 [CARGO 选择器源码](https://github.com/baowei10492/CARGO/tree/c80ec0824eb0497cfc08085c035eab02a3b4c403)。权重约 1.30 GB。在基础检查后执行一次真实 CPU 双向匹配，无需个人存档。重复运行可用 `mac.py check loretta`。

CARGO 在本项目数据上拟合的选择器没有公开下载地址。要复用它，在保有原实验的 Windows 项目根目录中运行下列命令。preview 只盘点，不生成文件。export 仅导出小型个人存档到你指定的私人设备。将示例路径换成真实的外部存储位置，保存终端打印的 SHA-256。

~~~bat
.\mcp_services\scene_review\.venv\Scripts\python.exe -B -X utf8 scripts\mac_port\personal.py preview
.\mcp_services\scene_review\.venv\Scripts\python.exe -B -X utf8 scripts\mac_port\personal.py export "E:\ChangeAgent-private.zip"
~~~

存档保留本机选择器、封存信息、两组示例和存在的建筑参考策略。若还需从缓存特征重算历史选择，导出时加 `--with-replay`。它不包括全量数据、原始实验、所有工作区改动或项目外研究资料。归档限本人私下使用，切勿上传至公开仓库。如果只需跑基础工具，无需此步骤。

在 Mac 上先完成 setup loretta，换成实际存档地址和导出时的 64 位摘要。

~~~sh
uv run --no-project --python 3.11 scripts/mac_port/personal.py restore "/Volumes/你的磁盘/ChangeAgent-private.zip" --sha256 "替换成导出时的摘要"
uv run --no-project --python 3.11 scripts/mac_port/mac.py demo
uv run --no-project --python 3.11 scripts/mac_port/mac.py demo --demo native
~~~

两例分别为人为加入平移和同一位置的原生对照，结果写入 outputs/mac-m3。可选 `--mode geo` 只用几何特征。可用 `--device mps` 单独尝试加速匹配，遇到算子问题请保留默认 CPU 方案。只有导出了重算所需数据时才运行 `mac.py replay`。重算已有特征和计数不会重新运行全量影像检测。

## 可以直接交给 Mac 上 Codex 的指令

~~~text
请在这台 Mac M5 上实际安装遥感变化复核项目。确认原生 arm64、Git 和 uv 可用。将 https://github.com/jqddd/rs-change-review-agent.git 的 codex/mac-m5-migration 分支克隆到新目录，已有仓库先核对分支和工作区，保留我原有的文件。阅读 scripts/mac_port/GITHUB_MAC.md，按说明用 uv 和 Python 3.11 运行 mac.py setup 和 list，验收四个服务、两个检查工具和两套 TinyCD 输出。再运行 mac.py setup loretta 核验官方文件和 CPU 双向匹配。若我提供个人存档和 SHA-256，核对后恢复，测试 demo 和 demo --demo native，有缓存再运行 replay。缺少存档时说明受限功能，继续完成公开部分。不要上传文件、推送 Git、调用付费 API 或读取我的密钥。最后用中文列出项目路径、提交号、每项实际结果、输出目录和未通过项。
~~~
