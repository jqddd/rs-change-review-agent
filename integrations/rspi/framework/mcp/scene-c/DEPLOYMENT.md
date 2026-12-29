# 建筑七后端离线部署补充

本页与 [初始化说明](README.md) 配合使用。prepare.py 校验全部七个必需后端，即使单个已登记作业只允许 SChanger，也要提供完整配置。以下为 Windows 部署。使用专用只读资产目录，不要将权重、私有登记、运行环境或下载的外部代码提交到 RSPi。

## 1. 准备来源

| 下文代号 | 来源及版本 | 用途 |
| --- | --- | --- |
| S | [交付分支固定版本](https://github.com/jqddd/rs-change-review-agent/tree/06ef4b05eec1023a373424852a7c8086d009af0c) | 业务源码、专家适配器、TinyCD、MCI、GZ、复核与参考库 |
| C | [历史服务固定版本](https://github.com/jqddd/rs-change-review-agent/tree/e27deaf4159f85eb303668127f8f5e18d67f5ea0) | SChanger 与 FOTBCD 的 stdio 服务及公共模块。与 S 分开放置 |
| U | [SChanger 固定版本](https://github.com/zhouziyu-cn/SChanger/tree/8ba2784c8570ddd4f1cebc1cfd9bb1bc2ed7acc8) | 网络和两种训练域的归一化 |
| F | [HybridSiam 固定版本](https://github.com/abdelpy/FOTBCD-datasets/tree/26daefbaec07b5bdd49ee65a84f4113c1913b108) | 模型结构与配置 |
| A | [AiTLAS v2.0.2](https://github.com/biasvariancelabs/aitlas/tree/v2.0.2) | BANDON 网络和预处理 |

按对应许可取得文件。使用 Git 原始字节，避免自动换行转换。已取得的版本可以复用，无需重复克隆或下载模型。先核对 [权重表](weights/README.md)。以下相对路径用 / 表示。

## 2. 组装外部目录

设 D 是私有部署目录，W 是其下的 scene-c/weights 目录，作为 RSPI_MCP_WEIGHTS_DIR。启动器单独使用 D/payload，不能把这段固定路径替换成 W。B 表示 W/week2/交付复验/盲验/batches/v2-f0db028-static。向已有目录合并文件时保留权重和其他已核准资产，勿用目录镜像删除其他文件。

| 来源 | 放置位置 |
| --- | --- |
| S/examples/scene_c/experts/week4 整棵目录 | W/week4，保留所有子目录，包含 GZ 及七后端共用适配器 |
| C 的七个文件，见下段 | B/candidate 和 D/payload/week4/local-verification/paired/layout/mcp-guide 两处，分别保留相对目录 |
| U 的 cd/SChanger.py、evaluation/evaluate.py、evaluation/normalization/s2looking.json 及 levir_plus.json | B/detectors/schanger/upstream 下原相对路径 |
| F 根目录的 config.py 和 model.py | B/detectors/french/Hybrid/ |
| 本目录 [预加载启动器](launchers/fotbcd_preload.py) | D/launchers/fotbcd_preload.py |
| S 的 mcp_services/mci_road/backend.py、mcp_services/common.py、algorithms/pair_grid/handoff.py | W/week4/peer-eval-1214/src 下原相对路径 |
| S 的 Multi_change/model 下 model_decoder.py、model_encoder_att.py、segformer.py 和 Multi_change/data/LEVIR_MCI/vocab.json | W/mcp-guide 下原相对路径 |
| 本目录 [run_bandon.py](bandon/run_bandon.py) | W/week3/BANDON-M5对比/扩展模型/run_bandon.py |
| A 的 aitlas/models/tinycd.py、aitlas/transforms/segmentation.py | W/week3/BANDON-M5对比/扩展模型/资料/aitlas-2.0.2 下原相对路径 |

C 中七个文件为 mcp_services/schanger/server.py、mcp_services/fotbcd/server.py、mcp_services/building_tile.py、mcp_services/levir_overlap.py、mcp_services/position_probe.py、mcp_services/native_grid/native_grid.py、algorithms/registered_coverage.py。两个服务入口分别使用下列 SHA-256。预加载器在启动前还会检查 FOTBCD 入口。

- SChanger · 84b232b32177b857c6a2bc8beb35fa5e4df89df58a27003304df1b32fbe74c2f
- FOTBCD · 85ef040c4aa26d3dc00a2f867ac637dc13e018a0ae5d56f0ca54755e00dea144

BANDON 通过适配器加载 transforms()。不要单独运行辅助脚本的离线评测命令。部署前按下表用 Get-FileHash 复核。摘要不匹配时检查版本和换行符，保留源码原有校验。

Windows 下请用文件复制方式将 `bandon/run_bandon.py` 原样放到上表的目标路径，再核对**目标文件**的 SHA-256。经编辑器另存或文本重定向可能把 LF 转成 CRLF，即使代码看起来相同也会被检测服务拒绝。请保留原有摘要检查。

| 文件 | SHA-256 |
| --- | --- |
| run_bandon.py | 0e17a5222a624adcb78944fb48df800eb713f6df8f09e303104c93ec509289b3 |
| tinycd.py | 225b9e8d71386c2ef6e82d7f361f8050f9c1d2bee3602dffe05ffce737c33abb |
| segmentation.py | 7d06e2faad1d5daac3d3567a2167197bdb3007102be044d0a52df8719cb89d1d |

## 3. 配置与复验

从 S/examples/scene_c/experts/deployment.template.json 生成私有配置。将每个服务的 command 指向其解释器，args 最后一项指向实际入口。保留原有服务名、工具名和专家参数。所有路径用绝对路径。按实际文件重新计算 command_sha256 和 entry_sha256，核准后再按 README 生成作业。

- scene_review、tinycd 直接使用 S 下各自服务。按对应 pyproject.toml 和锁文件准备独立环境。
- schanger 的 cwd 用 B/candidate，入口为其 mcp_services/schanger/server.py，SCHANGER_HOME 为 B/detectors/schanger。
- fotbcd_hybridsiam 在 Windows 使用 D/launchers/fotbcd_preload.py，cwd 用 D/payload/week4/local-verification/paired/layout/mcp-guide。entry_sha256 必须对应启动器本身。FOTBCD_SOURCE 指向 B/detectors/french/Hybrid，FOTBCD_WEIGHTS 指向 B/detectors/french/best.pth。按 C/mcp_services/fotbcd/requirements.txt 安装依赖，如使用独立依赖目录才设置 PYTHONPATH。本机验证为 Python 3.12、CPU PyTorch 2.7.1、NumPy 1.26.4、timm 1.0.20。直接调用原入口曾在工具发现后卡住。
- schanger_plus、bandon_tinycd、gz_dminet、mci 使用 W/week4/local-verification/reference-1217/seven/services/server.py。各自保留 -X scene_expert=后端名 和 SCENE_EXPERT_WEIGHTS。复验复用了 Python 3.12 检测环境，包括 torch、torchvision、MCP、Pillow、NumPy、imageio 和相应模型依赖。MCI 必须能导入 mcp_services.common。
- 删除部署模板中的 SCHANGER_OUTPUT、FOTBCD_OUTPUT，禁止复用旧输出目录。由宿主为每次请求注入输出路径。核对权重、入口和解释器后，按 README 进行 prepare、发现工具和实际调用。只测列表不能证明模型能推理。不要为了测试其他后端擅自扩大已登记作业允许的模型范围。

本机独立目录复验复用了已安装的解释器、依赖和已授权样例。其他操作系统或全新 Python 环境要重新验证。未提供私有输入、授权、网盘凭据或运行环境。

## 可选 TinyCD-WHU

1. 按 [可选权重清单](weights/SHA256SUMS.optional.txt) 将本地已授权权重安放到 `<assets>/RS-Weight/tinycd_whu/whu_best.pth`。`<assets>` 与其他后端使用同一个权重根目录。
2. 按 S 的 `mcp_services/tinycd_whu/pyproject.toml` 准备 Python 3.11 环境。在私有部署配置 `services` 中新增 `tinycd_whu`，使用该解释器启动 S 的 `mcp_services/tinycd_whu/server.py`，工作目录为 S。设置 `RS_WEIGHT_PATH` 为上述权重绝对路径，`tools` 为 `["rs_tinycd_whu_detect_buildings"]`，核准解释器和入口并填写 `command_sha256` 与 `entry_sha256`。本机验证使用锁定环境的 `RS_DEVICE=cpu`。
3. 在私有部署配置 `backends` 中新增 `tinycd_whu`。填入 `"domain": "whu"`、权重绝对路径 `checkpoint`、可选清单中的 `checkpoint_sha256` 和 `"tool": "rs_tinycd_whu_detect_buildings"`。重新核准部署摘要并运行 `prepare.py`。
4. 使用独立核准的来源登记。如果登记包含 `adaptive_backends`，其中须允许这次拟用的 `tinycd_whu`。省略该字段时沿用同域规则。用原生 256×256 RGB PNG 有序双期图执行 start、inspect、detect、review、statistics。选择 inspect 允许的后端，确认公开交付和产物。当前交付是刊发网格估计。
