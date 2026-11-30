# T10：BBUnet新增滑坡 MCP

服务 `mcp_services/bbunet/server.py`，工具 `rs_bbunet_detect_new_landslides`，能力资源 `rs://capabilities/bbunet`。它是实际加载官方滑坡任务权重的推理服务，使用独立uv环境，不改原Conda环境。源码、权重、输入和能力边界详见 `algorithms/bbunet/README.md`。

## 输入和调用

T10需要两期12波段 Sentinel-2 L2A、事件日期、已准备的高程/坡度/坡向和显式有效区，全部在同一256×256、10m投影网格；不能直接传原建筑演示的两张RGB PNG。

MCP工具参数：

```json
{
  "analysis_manifest": "D:/AIProjects/Change-Agent/RS-Dataset/mcp-smoke/t10/analysis_manifest.json",
  "output_dir": "D:/AIProjects/Change-Agent/outputs/mcp-t10"
}
```

返回概率、候选Mask、有效区和追溯记录的绝对路径。Mask为0/1/255，保留GeoTIFF的CRS、仿射变换和NoData。每次创建新目录，不覆盖上次结果。默认阈值0.5为实验值；判断规则是严格大于。

客户端配置已登记到项目 `.codex/config.toml`、`configs/mcp/codex.example.toml` 和 `configs/mcp/servers.example.json`，保留已有服务。现在累计10个服务、11个工具，T07有两个工具。需让客户端重载配置才能发现T10；没有声称当前对话已热加载。原 DeepSeek/Lagent 入口不会自动改用MCP，也尚未增加自主调度策略。

## 环境和权重

PowerShell在项目根目录重建单个环境：

```powershell
.\scripts\setup_mcp_services.ps1 -Service bbunet
```

依赖固定在该服务 `pyproject.toml` 与 `uv.lock`。权重已经下载到 `RS-Weight/bbunet`；原作者文件 `bbunet_r18.pt` 保留，运行使用逐张量不变的安全派生文件 `bbunet_r18_state_dict.pt`。服务不联网下载权重或编码器，缺失、替换、hash不符均报错。

迁移机器时，把官方文件放入集中目录，然后在锁定环境中准备安全运行副本；脚本只接受已经固定hash的原作者文件，保留原文件，也不覆盖hash不符的现有副本：

```powershell
.\mcp_services\bbunet\.venv\Scripts\python.exe -B .\scripts\prepare_bbunet_checkpoint.py
```

配置中 `RS_DEVICE="auto"`：CUDA可用时选GPU，也可以显式设为`cpu`或`cuda`；显式要求CUDA但不可用会报错。CPU和本机RTX4060均已实际运行。

## 验证和重跑

生成明确标注的合成样例：

```powershell
.\mcp_services\bbunet\.venv\Scripts\python.exe -B .\scripts\make_bbunet_fixture.py
```

真实MCP验收（不需要API Key或大模型）：

```powershell
.\work\mcp-tooling\bin\uv.exe --directory .\mcp_services\bbunet run --frozen --no-sync python ..\..\scripts\validate_manifest_mcp_services.py --server bbunet --device cpu --repeat 2
```

将`--device cpu`换为`--device cuda`可验证GPU。客户端真实启动stdio服务，发现工具/schema/能力资源，测试错误输入，执行两次官方权重推理，并检查输出路径、网格、NoData和输入不变。

单独运行输入/输出契约检查：

```powershell
.\scripts\run_mcp_checks.ps1 -Scope t10
```

部分输出契约检查使用显式mock，不能替代真实模型；两者证据分别保留。验证结果见 `reports/mcp-t10-20261128`。该目录沿用任务于11月28日启动的日期，最终验收于11月29日完成。

## 当前验证范围

官方滑坡任务权重、架构、预处理与MCP调用已跑通。合成样例仅用于检查代码、数据和坐标，光谱扰动区域不是滑坡GT；即使输出候选Mask也不能当作准确性证据。真实新增滑坡、历史裸地/施工负例、完整无变化区域、小滑坡和跨事件效果仍待独立数据验证。没有用论文正例筛片协议冒充完整场景精度。
