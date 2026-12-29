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

如果已有独立批准的建筑服务，可用 `--extra-services /abs/path/to/building.json` 合入。额外服务需要使用独立名称。建筑场景的宿主授权、模型后端和参考资料仍按上游附件接口设置。

## 覆盖范围

T02–T06 提供已登记的 RGB 服务，T03、T06、T15 共用 IR-MAD，T06 另有 Dynamic World。T07 使用 S-CCD，T08 包含 Sentinel-1 功率比、WorldFloods 和 FloodViT，T09 包含 dNBR 与 Prithvi，T10 使用 BBUnet，T11 使用 ChangeOS，T12 提供同模态 SAR 变化，T14 使用 FC-Siam-diff，T15 另有 CVA，T16 使用 COLD，T17 包含 M3C2 与 C2C，T18 使用 AnyChange。T13 由上游标为未发布。专业产品是否可执行还取决于本次输入、原生运行时和已核准策略。

## 宿主配置示例

以下片段展示 settings.json 结构。按实际环境补齐每项服务，路径和策略由部署者确认。work_root 与项目目录互不包含。权重根须按放置表提供完整的跨场景 14 项。生成命令会检查这些文件，不会联网下载权重。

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

spectral、distance、optical_water 和 new_flood 由部署者另配。以下参数仅复现研究样例，先评估适用性再使用。new_flood 需要单独的策略文件，合成测试参数不适用于真实观测。sar_triplet 与 hls_burn 无需策略，不得额外传入。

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

原 256×256 PNG 服务仍按 scene-c 说明安装和审核。需要使用统一入口时，通过 `--extra-services` 提供含 mcpServers 的受控配置，最少包含 scene_review 和实际允许的建筑后端。在 settings.json 中补充 `building_backends` 名称数组。相同服务名不能重复登记。普通建筑权重按上游 `agent_framework/domain_registry.py` 的路径放在 checkpoint_root 下，服务中 RS_WEIGHT_PATH 须与解析出的路径一致。示例为 `RS-Weight/tinycd/levir_best.pth` 和 `RS-Weight/tinycd_whu/whu_best.pth`。与旧目录共享内容时可使用经审核的文件硬链接，两个位置仍须各自校验。SChanger 和 HybridSiam 须使用上游 `building_expert.py` 的独立入口与批准摘要。

可选 `building_references` 包含 root、python、python_sha256、fingerprints_sha256、feature_manifest_sha256，按上游 buildings.py 检查。不要把旧 web.json 的 references 直接复制到该字段。原 8 个后端与统一入口 9 个候选仅重合 4 个。BANDON、GZ-DMINet、MCI 和 SChanger+ 继续由标准建筑服务处理。BIT、ChangeFormer-LEVIR、SNUNet、DDPM-CD 和 Changer-S2Looking 需要额外权重和审核，未默认启用。不要把未核准的后端列入数组。

部署配置不能预置 building_registration。统一入口按本轮文件单独核对同源、时序、覆盖和网格，用户同意后才可按未知域估计。缺必需信息时停止。未经证实的来源不能当作已知参考域。
