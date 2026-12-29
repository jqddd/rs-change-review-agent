# scene-c 双时相建筑变化检测

[接收方部署顺序与排障](../scene-router/DEPLOYMENT.md)

通过 stdio 调用 [固定版本的 Scene C](https://github.com/jqddd/rs-change-review-agent/tree/06ef4b05eec1023a373424852a7c8086d009af0c) WebJobs。仅面向本机受信任、单人使用的 RSPi 项目。原生 256×256、无透明通道、RGB8 光学 PNG 按 T1、T2 提交。不要输入可视化拉伸图、截图或未配准的任意两张图片。输出是原网格像素估计，未执行独立配准核验，无地理坐标和实地面积。严格模式可直接终止估计。未知来源没有精度保证。

**输入权限边界**　登记一对样例不会把服务限制为只处理这一对。WebJobs 对两张内容不同、未登记且未触发反序等拒绝条件的输入，也会按 `estimate_allowed` 创建筛查作业。通过质量与支持检查后，quick 模式可能发布估计。指纹命中无法证明来源。请为每个授权范围单独建立项目，只在 inputs/ 放入允许当前用户处理的影像，隔离其他项目和客户资产。服务校验路径，无法证明文件来自本轮上传。

## 安装与外部资产

在本目录建 Python 3.11 独立环境。以下以 PowerShell 为例。所有占位路径均需替换，源码用只读干净 checkout。安装依赖、部署模型与生产调用应分开。

```powershell
git clone https://github.com/jqddd/rs-change-review-agent.git /abs/path/to/scene
git -C /abs/path/to/scene checkout --detach 06ef4b05eec1023a373424852a7c8086d009af0c
$env:SCENE_SOURCE_ROOT = '/abs/path/to/scene'
$env:RSPI_MCP_WEIGHTS_DIR = '/abs/path/to/weights'
py -3.11 -m venv .venv
$py = '.venv/Scripts/python.exe'
& $py -m pip install -r requirements.txt
& $py -I -B -X utf8 -m unittest discover -s tests -v
```

无权重测试只需要该源码和服务环境。模型推理另需以下离线资产。

1. 按 [权重说明](weights/README.md) 安放七套 M5 权重和 DINOv2-S。默认根目录为本目录的 weights。固定源码内的 examples/scene_c/references 提供八域各十对参考特征与 393 条指纹，初始化时从这些文件重建。禁止混用其他版本的库。统计环境本机验证组合为 numpy 1.26.4、Pillow 10.4.0、opencv-python-headless 4.11.0.86、scikit-image 0.25.2。独立 DINO 环境用 numpy 1.26.4、Pillow 10.4.0、torch 2.8.0 CPU、transformers 4.56.2、safetensors 0.6.2。
2. 按固定源码 examples/scene_c/experts/README.md 准备外部服务、原模型代码、归一化文件、词表和独立解释器。将该目录的 deployment.template.json 复制到受信任的私有目录，替换所有占位值。令 `<assets>` 为权重根目录。scene_review、tinycd 入口使用固定源码 mcp_services 下对应 server.py，cwd 为源码根。SChanger 与 HybridSiam 需要外部服务。四套增补入口及依赖保留上游目录层级。移除服务 env 的 SCHANGER_OUTPUT 和 FOTBCD_OUTPUT，输出由宿主逐作业分配。逐一核准 Python、入口和权重摘要并填写 command_sha256、entry_sha256、checkpoint_sha256。检验过的外部启动器若与模板不同，须单独审核实际入口及摘要。请按[部署补充](DEPLOYMENT.md)取得外部源码、配置目录和 Windows 启动器。初始化要求完整七后端，可另外启用 TinyCD-WHU。
3. 按固定源码 docs/scene-c-job.md 核准一对有来源记录的原始样例、来源清单和独立登记 JSON。登记须包含 id、target、intent、declared_source、manifest_sha256、before_sha256、after_sha256、source、same_parent、temporal_pair、source_conflict 和 published_grid_comparable，按证据填写。示例作业可用已登记 S2Looking 样例及其已获准的 adaptive_backends。未登记图对只复用部署，不继承样例的来源或时相证明。部署与登记的 SHA-256 由可信审批记录提供。

## 初始化与接入

项目目录须已存在。选择全新的私有输出目录，置于项目、上传区和 Git 仓库之外。解释器、模型、服务及参考库均只允许部署人写入。

```powershell
& $py -I -B -X utf8 prepare.py `
  --deployment /abs/private/deployment.json --deployment-sha256 '<approved-sha256>' `
  --registration /abs/private/registration.json --registration-sha256 '<approved-sha256>' `
  --manifest /abs/private/source.json --before /abs/sample/before.png --after /abs/sample/after.png `
  --stats-python /abs/stats/Scripts/python.exe --dino-python /abs/dino/Scripts/python.exe `
  --project /abs/workspace --output /abs/private/new-config
```

把打印的 SCENE_WEB_CONFIG、SCENE_WEB_SHA256 和上面的绝对路径填入 [mcp.example.json](mcp.example.json)。如单独使用 SCENE_DINO_DIR，初始化与运行时均需设置。迁移目录或更换资产后重新核准并生成配置。将 scene-c 条目合并到受信任项目的 .pi/mcp.json，或在 Web 设置的连接器中填写相同字段。请确保项目与初始化时的目录一致。保持 autoEnableCodemode 为 false，避免转发宿主密钥。回到 RSPi 根目录验证。

```powershell
pnpm rspi mcp list --json
pnpm rspi doctor
```

Windows 需在 stdio 读取前加载原生库。首次冷启动或磁盘繁忙可能超过 doctor 探活时限。可把示例 args 中的 `"-B"` 替换成 `"-X", "pycache_prefix=/abs/private/pycache"`，用受信任的独立缓存目录并先执行一次工具发现。

## 工具与验收

RSPi 配置名 scene-c，工具前缀 `mcp__scene_c__`。六项操作都会记录状态、写文件或终止作业，均声明 destructiveHint。上传目录必须是项目内真实的 inputs/ 目录。只提交当前用户提供的相对路径，不接受客户端输出路径。同一连接按顺序调用，重连后需重新 start。

| 工具 | 参数与作用 |
|---|---|
| start | `{"attachments":["inputs/before.png","inputs/after.png"],"mode":"quick"}`，返回 job_id。mode 也可为 strict |
| inspect | job_id，检查质量、支持范围、可用后端及选模参考 |
| detect | job_id、backend，可传 selection_reason。仅选择本次 inspect 返回的候选 |
| review | job_id，复核当前掩膜 |
| statistics | 仅 job_id，统计变化像素和区域。与 review 可交换顺序 |
| diagnose | job_id，主动终止本次尝试，不用于查询进度 |

默认七个后端为 tinycd、schanger、fotbcd_hybridsiam、schanger_plus、bandon_tinycd、gz_dminet、mci。启用 tinycd_whu 时，detect 的工具定义也会列出该后端，实际候选仍以本次 inspect 为准。指纹、统计特征和 DINO 距离仅供参考。已登记样例可能只允许一个模型。只有 public_delivery 为 true 且文件核对通过才算交付。核查返回的 result_path 和 delivery_dir，后者位于 `outputs/scene-c/<job_id>/run/job/customer-delivery`，含 mask.png、support.png、overlay.png、report.json 和 report.md。像素标签 0/1/255 依次代表无变化、候选变化、无效。coverage 数值按像素计，区域数按个计，报告 change_ratio 为无量纲比例。空掩膜不证明没有实际变化。
