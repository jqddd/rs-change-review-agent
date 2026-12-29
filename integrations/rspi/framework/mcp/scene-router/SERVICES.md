# Scene C 附件工作流部署配置

`deployment.py` 读取部署方维护的私有 JSON，复用固定 Scene C 源码的产品和检查点登记，生成两个文件。

- `services.json` 是附件工作流读取的 `mcpServers`。一个 `multidomain` 进程提供 BiFA（SYSU、DSIFN、CLCD）、IR-MAD、WorldFloods、FloodViT 和 C2C。
- `deployment.json` 的 `python` 用于启动附件工作流，其余字段传给上游 `runSceneC` 的 `deployment`。宿主根据每次请求的授权和对齐证据设置 `confirm_alignment`。

## 生成

```powershell
& $workflowPython -B mcp/scene-router/deployment.py --settings $settingsFile --out $privateOutputDir
```

输出目录和工作目录需要先创建。配置由部署方管理，并放在用户上传目录外。生成脚本检查登记的权重路径和 SHA-256。

| 配置字段 | 用途 |
| --- | --- |
| `source` | 固定的 Scene C 源码根目录 |
| `python` | 运行附件工作流的 Python 绝对路径 |
| `selector_python` | 可选。运行上游选择器的 Python，默认使用 `python` |
| `detector` | 可选。检测器默认 Python，默认使用 `python` |
| `python_by_service` | 可选。为 MCP 服务名指定独立环境。`multidomain` 环境需要满足 BiFA、两种洪水模型及 CPU 专家算法的运行依赖 |
| `overlays` | 可选。为需要隔离依赖的普通服务指定受信启动脚本，调用约定与 `bind.py` 一致 |
| `checkpoint_root` | 已按上游登记相对路径放置的权重目录。省略时先读取 RSPI_MCP_WEIGHTS_DIR，再使用本目录 weights |
| `work_root` | 私有工作区，要求与项目目录互不包含 |
| `cloudcompare` | 可选。将已核验的 CloudCompare 可执行文件绝对路径传给 M3C2 |
| `approved_bundled_policies` | 可选。部署方逐项核准使用的上游内置研究策略名称数组，默认为空 |
| `policy_by_profile` | 可选。外部策略的绝对路径。仅 spectral、distance、optical_water 也支持内联对象 |

本次无需 --extra-services。生成器从固定上游读取建筑后端，加入 scene_review，校验启动文件、解释器和权重。替换文件或移动路径后重新生成配置。旧配置如果包含 sar_flood 或 new_flood，请先移除，再重建服务。

## 覆盖范围

T01 见下方建筑配置。T02–T06 提供已登记的 RGB 服务，T03、T06、T15 共用 IR-MAD，T06 另有 Dynamic World。T07 使用 S-CCD，T08 包含 光学 WorldFloods 和三期 FloodViT，T09 包含 dNBR 与 Prithvi，T10 使用 BBUnet，T11 使用 ChangeOS，T12 提供同模态 SAR 变化，T14 使用 FC-Siam-diff，T15 另有 CVA，T16 使用 COLD，T17 包含 M3C2 与 C2C，T18 使用 AnyChange。T13 由上游标为未发布。专业产品是否可执行还取决于本次输入、原生运行时和已核准策略。 双期 SAR 新增洪水 R057 仅保留在上游，生产入口拒绝该用途，不允许借 T12 替代。

## 宿主配置示例

完整环境路径可从 [Windows 模板](settings.example.json) 开始修改。下方仅为结构示例。work_root 与用户项目互不包含。权重根须提供放置表的 22 份文件。生成器在本地检查，不会联网下载。

```json
{
  "source": "/srv/rs-change-review-agent",
  "python": "/srv/router-env/bin/python",
  "checkpoint_root": "/srv/scene-weights",
  "work_root": "/srv/private/requests",
  "detector": "/srv/algorithms/default/bin/python",
  "python_by_service": {
    "multidomain": "/srv/algorithms/multidomain/bin/python",
    "prithvi_burn": "/srv/algorithms/prithvi/bin/python"
  },
  "policy_by_profile": {}
}
```

请按上游 profiles.py 的产品名称填写 policy_by_profile。需要策略的产品在策略缺失时不可用。研究样例参数或合成数据阈值不能直接用于真实业务。M3C2 另需提供经核准的 CloudCompare 可执行程序及插件。每个检测环境用同版源码和对应依赖进行测试。服务发现只证明进程可启动并能列出工具。

固定版上游的 `mcp_services/cross_scene/prepare.py` 提供 11 份策略。可核准的名称为 open、landslide、historical、dnbr、urban、hyperspectral、significance、sar_pair、online、damage、crop_probabilities。例如已审核开放类别变化和历史断点时，可在 settings.json 中加入 `"approved_bundled_policies": ["open", "historical"]`。同一名称不能在两处重复登记。

spectral、distance、optical_water 由部署者另配。以下参数仅复现研究样例，先评估适用性再使用。sar_triplet 与 hls_burn 无需策略，不得额外传入。请勿添加 new_flood。

```json
{
  "policy_by_profile": {
    "spectral": {"calibration_status":"experimental","change_tail_threshold":0.01,"max_iterations":50,"tolerance":0.0001},
    "distance": {"calibration_status":"experimental","distance_threshold_m":0.3},
    "optical_water": {"calibration_status":"experimental","water_probability_threshold":0.5,"cloud_probability_threshold":0.5}
  }
}
```

## 建筑配置

默认使用上游 REGISTERED_TOOLS 的七个后端和独立的 scene_review 复核服务。完整部署无需填 building_backends 或设置模型优先级。依赖复用依据固定源码的环境和服务定义。默认 detector 可采用 changeformer_dsifn 环境，torch 和 torchvision 必须匹配，确保可导入 tqdm。scene_review 默认使用宿主解释器。

| 登记号 | 服务 | 窗口 | 独立安装时可采用的服务环境 |
| --- | --- | --- | --- |
| R001 | tinycd | 256 | tinycd |
| R002 | tinycd_whu | 256 | tinycd_whu |
| R003 | bit | 256 | changeformer_dsifn |
| R006 | changeformer_levir | 256 | changeformer_dsifn |
| R009 | snunet | 256 | tinycd |
| R012 | ddpm_cd | 256 | changeformer_dsifn，扩散和检测头两个权重须同目录 |
| R028 | changer_s2looking | 1024 | changer_s2looking，使用已转换的权重 |

BIT、ChangeFormer-LEVIR、SNUNet、DDPM-CD 没有独立 uv.lock。可用 python_by_service 指向表内的解释器，或复用经核验的兼容环境。本次实测七个后端共用一个已安装的检测环境。DDPM-CD 单次 256 双图本机完整流程约 136 秒，需预留足够等待时间。

未知来源的 1024 双图默认仍按 256 分块。产品确实按 1024 整幅处理时，可沿用上游附件契约，在问题末行提供 `观测信息：{"products":{"tile_size":1024}}`。这只声明产品窗口，不提供模型名。由 inspect 给出合格候选。不可从图像尺寸推断来源或伪造同域证据。

默认可按未知域估计，无需旧版特征包。可选 building_references 只接受上游 buildings.py 核准的 root、python、python_sha256、fingerprints_sha256、feature_manifest_sha256。未配置时，不得声称命中指纹或获得同域精度。

部署配置不能预置 building_registration。统一入口按本轮文件单独核对同源、时序、覆盖和网格，用户同意后才可按未知域估计。缺必需信息时停止。未经证实的来源不能当作已知参考域。
