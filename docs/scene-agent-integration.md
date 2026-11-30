# 场景 C Agent 联调

在 `integration/scene-c-agent` 使用同一个 Lagent 入口。模块一、二/三、四、六、七提供 5 个服务，模块五提供原有 6 个检测后端和 T01–T18 的 18 个服务。T01 的服务 ID 是 `tinycd`，原建筑检测封装在集成配置中使用 `scene_tinycd`。两者共享模型家族。使用第二模型提供复核证据时可选 BIT。

## 在项目根目录启动

按 [Agent 安装说明](mcp-agent.md) 安装 Agent 和 T01–T18 的独立环境，按[模块注册表说明](../scene_c_mcp/README.md)准备原有 11 个服务并导出本机配置。集成分支已包含服务源码。在单个检出目录安装全部服务时，注册表 roots 文件的每个值都可以填同一个仓库绝对路径。已有分开安装的环境时，可复用导出的解释器路径；权重仍须能在集成目录或后端指定的位置读取。

下面的第一个参数指向该机实际导出的 JSON。这里沿用学习工作区的父目录布局。

```powershell
python scripts/configure_scene_agent.py ../scene-c-mcp.local.json outputs/mcp-local/services.json
$agent = '.\agent_runtime\.venv\Scripts\python.exe'
$config = 'outputs/mcp-local/services.json'
& $agent scripts/run_mcp_agent.py --config $config --list-tools
& $agent scripts/run_mcp_agent.py --config $config --services pair_grid,quality_registration,preprocess,scene_tinycd,change_review,change_statistics --image-before algorithms/bit/samples/A/test_77_0512_0256.png --image-after algorithms/bit/samples/B/test_77_0512_0256.png --max-calls 16 --max-turns 20 --require-tool --require-report
```

输入框可测试「这是一对数据提供方已确认按像素对应、整块有效的建筑样例。请检查输入，检测并复核。最终报告用初始 mask 统计建筑变化占比和片数，交付 Markdown 和 JSON。」Key 从环境变量或本机隐藏输入读取。去掉 `--services` 可让模型看到完整工具目录。

`--require-report` 用于明确要求文件的任务。它检查本轮模块七生成的 Markdown、JSON 和各场景状态，文件验证后会把路径附在答复末尾。测试拒绝检测、补充数据等分支时去掉该选项，让 Agent 在合适的步骤停下。

## 重跑验收

```powershell
& $agent -m unittest discover -s tests/agent -v
& $agent scripts/validate_scene_agent.py --config $config
```

第二条使用预设决策和真实 Lagent、MCP、算法。每一步都从上一次工具观察中获取结果。运行目录为 `outputs/mcp-scene-tests/<run>/`，包含各分支的调用参数、返回和最终摘要。可用 `--cases registration budget` 选择用例。

| 用例 | 检查点 |
|---|---|
| accept | 对已对齐的同图检查、检测、复核，交付 0 像素、0 片 |
| baseline | 公开建筑样例、初检、翻转证据、重新诊断、保留原结果与显式采用候选两种统计 |
| grid_roundtrip | 双期切块、批次检测、回填 GeoTIFF、有效区统计 |
| repair | 人为曝光偏差、直方图匹配、重检、检测与统计 |
| registration | 人为平移、校正、返回部分有效区域，停止向仅支持全有效区的后端传递 |
| insufficient / refused | 无纹理缺证据、过大位移拒绝校正，转人工 |
| failure / budget | 输入路径错误、调用预算耗尽，检验诊断或停止原因 |
| repair_failure / partial_coverage | 修复收到非 RGB 输入时停止；部分有效的掩膜只统计有效范围 |
| alternative | 将真实 TinyCD 和 BIT 掩膜交给模块六计算差异，记录保留原结果的决定 |
| library_delivery | T01 输出交给模块六、七，用 MCP 内联参数生成 Markdown 和 JSON 并核对原始计数 |

样例原有 TinyCD 入口预测 11,916 像素、3 片。一次 T01 CPU 运行预测 11,917 像素、3 片。两张掩膜相差一个像素。报告应以本次选定文件为准。自动对齐检查对该样例返回 unknown，复现依赖数据提供方的对齐前提。去斑候选移除 13 像素是一次受控选择，生产中采用候选需要对应证据。

真实模型运行记录在 `outputs/mcp-agent/<run>/`。验收时核对 `agent_result.json`、`invocations.json` 和实际生成的报告。重点查业务状态、最终掩膜路径、有效像素数以及回答中给出的文件。模型结束回答或执行过一次工具，都不能单独证明交付完整。
