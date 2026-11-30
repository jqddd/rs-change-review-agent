# T06–T09：产品、时序与光谱规则工具

四项采用已选路线实现为独立 CPU MCP 服务，不是四个新的双期 RGB 神经网络。每个服务仍有自己的 uv 项目、锁文件和 `.venv`，不向原视觉模型环境混装依赖。当前共9个服务、10个工具：T07分别提供初始化和增量更新。

## T06：多期作物覆盖向建设覆盖候选

工具 `rs_dynamicworld_detect_crop_conversions`，服务目录 `mcp_services/dynamicworld_transition`。

输入为**已经导出的 Dynamic World 九类概率 GeoTIFF 序列**、日期、显式有效区、匹配季节窗口和有hash的命名策略。它计算前后地类、目标概率与持续性支持、观测覆盖及候选 Mask，保留10m投影网格与NoData。

它没有连接 Earth Engine，也没有部署或运行 Dynamic World TensorFlow 网络。输出是有限时间窗内的 crop→built 候选；不认定永久用途、法定耕地或逐栋建筑。首版阈值未校准。默认 `RS-Dataset/mcp-smoke/t06/analysis_manifest.json` 为明确的合成概率产品。

详细输入、规则与来源：`algorithms/dynamicworld_transition/README.md`。

## T07：官方 S-CCD 点时序监测

服务目录 `mcp_services/sccd_monitor`，采用官方 Windows pyxccd1.1.1，NumPy2.0.2单独隔离。

- `rs_sccd_initialize_monitor(analysis_manifest, output_dir)`：使用历史观测初始化原生 S-CCD 状态。
- `rs_sccd_update_monitor(analysis_manifest, state_path, output_dir)`：载入上次状态，处理严格更新的观测并输出新状态。

输入是一像素/代表点的有日期六波段反射率时序、QA、观测截至日期、传感器/位置/单位身份和冻结策略；不是两张RGB，也尚不是整幅农田栅格自动监测。

状态采用有完整性检查的 JSON+NPZ，`allow_pickle=False`；更新不覆盖旧状态。拒绝错地区、错单位、策略变化、旧观测重放、日期乱序及未来数据泄漏。输出原生监测状态、季节/趋势资料和异常/断点证据，不推断作物种类、干旱/病虫害病因或完整SOS/EOS物候日期。

默认初始化清单 `RS-Dataset/mcp-smoke/t07/manifest.json`，更新清单 `update_manifest.json`。作者公开的502期农业点观测，按361期历史+141期新观测实际跑通初始化、无pickle恢复和更新；另有合成正常季节/持续变化检查。该首版为标准六波段API，不宣称复现作者flex五波段加EVI教程分数，也没有真实农业事件GT效果验收。

## T08：双期SAR新增开阔水面淹没候选

工具 `rs_sentinel1_detect_new_flood`，服务目录 `mcp_services/sar_flood`。

输入为**已标定、地形校正、兼容轨道和极化的 Sentinel-1 GeoTIFF**，以及灾前水体、永久水体和度数坡度。计算明确的灾后/灾前线性功率比及对应dB变化，使用共同有效邻域平滑，再执行水体、坡度和连通区域过滤。没有原始SAFE标定、自动配准或自动准备辅助资料。

方法登记为 **UN-SPIDER-inspired 本地功率比变体**。源教程的经验dB数值商与这里的线性功率比不同，本工具不声称逐值复现原GEE脚本，也不照搬1.25为线性比阈值。当前只提供未校准的开阔水面候选，未验证城市双散射或植被下淹没。

默认 `RS-Dataset/mcp-smoke/t08/analysis_manifest.json` 为合成SAR与辅助图。详细物理单位、过滤次序与来源见 `algorithms/sar_flood/README.md`。

## T09：dNBR火烧光谱变化候选

工具 `rs_dnbr_detect_burn_changes`，服务目录 `mcp_services/burn_change`。

输入为已对齐的火前后 NIR/SWIR2 GeoTIFF、明确波段名称、scale/offset、处理级别、日期及质量掩膜。计算两期NBR与未乘1000的dNBR，输出连续指数、实验阈值候选和有效区；普通RGB不满足条件。

默认策略0.2是未校准工程值，不是已接受的火烧严重度等级。输出不能认定火灾原因、严重度或建筑烧毁等级。默认 `RS-Dataset/mcp-smoke/t09/analysis_manifest.json` 为合成光谱样例；详细说明见 `algorithms/burn_change/README.md`。

## 如何调用

T06、T08、T09 统一接收 `analysis_manifest` 和 `output_dir` 两个绝对路径。T07初始化相同，更新多一个绝对 `state_path`；应取初始化返回的 `monitor_state` JSON路径，不是NPZ数组路径。

清单把多期数据、波段/单位、坐标、质量及冻结策略组织为一个JSON文件；不能把旧的 `image_before/image_after` RGB参数直接套到这些工具。

项目 `.codex/config.toml` 和客户端示例均已登记新服务。客户端需重载配置；当前对话没有热加载新工具的证据。原 DeepSeek 聊天入口没有自动切换为MCP。

在项目根目录 PowerShell 运行真实协议验收，无需大模型和API Key：

```powershell
.\work\mcp-tooling\bin\uv.exe --directory .\mcp_services\burn_change run --frozen --no-sync python ..\..\scripts\validate_manifest_mcp_services.py --server all --repeat 2
```

可将 `--server all` 改为 `dynamicworld_transition`、`sccd_monitor`、`sar_flood` 或 `burn_change`。该脚本在各自uv环境中启动服务，读取工具/能力资源、检查错误输入、实际运算两次并核验文件；S-CCD还执行增量更新、错身份与重放拒绝。首次初始化状态和新状态都不会被覆盖。

旧的 `scripts/validate_mcp_services.py` 仍只验证T01–T05图像模型服务。

依赖隔离后，不应在一个旧环境中对全部 `tests/mcp` 直接 discover。使用：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_mcp_checks.ps1 -Scope all
```

脚本按每个工具对应环境运行各自测试；`-Scope vision` 只检查T01–T05相关实现，`-Scope manifest` 只检查T06–T09。环境重建仍使用 `scripts/setup_mcp_services.ps1`，或传入 `-Service sccd_monitor` 等。

## 本次验证能说明什么

按用户当前没有业务数据的条件，T06/T08/T09 使用明确标注的合成 GeoTIFF；T07额外使用作者公开点时序，并有合成异常对照。它们证明真实代码、原生算法、坐标、有效区、状态和MCP接口能运行，不证明独立农业/洪水/火灾场景效果。

没有发起GEE授权、在线导出或云付费任务。真实数据接入、场景阈值校准、永久用途判定、全图时序扩展、独立事件精度和Agent调度收益仍需后续验收。运行记录见 `reports/mcp-t06-t09-20261128`。
