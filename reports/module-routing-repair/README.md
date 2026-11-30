# 场景 C 建筑变化链路修复验收

本轮在集成基线 `e7998bc` 上验证模块一至七的交接。模块二和三共用一个 MCP 服务，模块五固定为 TinyCD。正式业务样例约定输入为一对全有效的 256×256 RGB 图块，目标为建筑变化像素、占比和区域统计。

后续已使用 S2Looking 和 FOTBCD-Binary 扩展验收，有按模块整理的 MCP 清单、可现场复演的命令及漏检实例。[跨数据集验收报告](../building-dataset-acceptance/README.md)

## 验收记录

- Agent 单元与回归测试通过 27 项。另跑了网格、质量、配准、复核、统计模块已有的 47 项测试，全部通过。
- 提供受控决策、调用真实 MCP 的 14 个场景全部通过。其后单独重跑配准用例，直接检测、切块、给改名文件做亮度修复、读取旧版配准图这四次尝试均按预期被拒绝。
- 修复提交 `0fc3538` 上，真实 DeepSeek 加本机 MCP 的原样例正式轮通过 18/18，局部变化样例通过 7/7。组合异常、保留原 mask、采用候选、补证转人工另做一次独立重复，通过 4/4。[逐例验收记录](evidence.json)

修复前的真实模型正式轮为 8/18，局部变化定向轮为 4/7。开发期间的首轮为 15/18，发现提前转人工和工具名错误会消耗复核预算。下一版正式轮为 14/18，定向轮为 6/7，失败集中在合同解析。明确字段类型、缺省值和已配置的单块任务后，开发轮回到 18/18 和 7/7。服务故障和不可读产物由验收桥接层注入。固定样例的通过数用于验证分支，可疑斑块的真实性仍需独立证据。

## 分支如何处理

| 输入或观测 | 处理和终点 |
|---|---|
| 缺少文件、网格不兼容 | 在模块一记录原因并停止。 |
| 质量正常，已获得对齐依据 | 调用五生成初始 mask，再调用六实际复核，最后由七交付。零变化也经过复核。 |
| 曝光问题且允许修复 | 四生成派生图。二重新检查，随后三检查这对实际用于检测的影像。修复失败或仍有告警时停止。 |
| 质量恢复后发现错位 | 三尝试配准。校正图带有效区标记和覆盖像素数。对部分有效图块，Agent 停止，全有效 RGB 检测和切块入口也拒绝直接使用。 |
| 对齐未知或位移过大 | 未知时只接受本次输入已有的独立对齐声明。拒绝配准时停止。 |
| 保留原 mask | 七使用六记录的初始版本。原样例是 11,916 / 65,536 个变化像素，占 18.18%，3 片。 |
| 交付规范明确排除小于 16 像素的斑块 | 六生成候选，用候选再次复核，记录父决定、文件路径和 SHA-256。七读取经复核的候选。原样例是 11,903 个变化像素、2 片。 |
| 要求翻转补证，独立证据仍不足 | 六记录概率、同模型翻转结果和待查区域。七在 JSON 与 Markdown 中标出待人工复核，并列出待查斑块的面积和像素外接框。 |
| 检测、复核、报告服务失败，或预算耗尽 | 返回停止原因和已取得的证据。报告文件缺失时，本轮没有可交付的报告。 |

受约束的 Agent 会用真实模型从请求中提取修复授权、候选策略和独立对齐声明。Lagent 逐步调用 MCP，运行时按工具观测决定允许的下一步并绑定实际文件参数。模型每步只能请求获准的工具。这里评估的是这种有约束的运行方式。它与修复前允许模型自由选择下一步的基线有区别。

七仍可独立统计已有 mask。在受约束的复核链路中，七须核对六给出的决定、mask 和有效区。旧版配准产物依靠同目录的 `aligned.png` 和 `valid.png` 识别部分有效区，新版产物另有 PNG 内嵌标记。

## 复跑

在仓库根目录的 PowerShell 执行下列命令。本地服务和模型环境使用集成分支现有的 `services.json` 配置。

```powershell
$py = '.\agent_runtime\.venv\Scripts\python.exe'
$cfg = 'outputs/mcp-local/services.json'
& $py -m unittest discover -s tests/agent
& $py scripts/validate_scene_agent.py --config $cfg --module-routes

# 下列三条验证需要已配置的 DeepSeek API 账户
$env:DEEPSEEK_API_KEY = [Environment]::GetEnvironmentVariable('DEEPSEEK_API_KEY','User')
& $py scripts/validate_module_routes.py --config $cfg --original-pair
& $py scripts/validate_module_routes.py --config $cfg --cases mask_keep mask_update mask_insufficient_evidence mask_unreadable detector_unavailable report_unavailable review_budget
& $py scripts/validate_module_routes.py --config $cfg --original-pair --cases quality_and_offset mask_keep mask_update mask_insufficient_evidence
```

在交互入口 `scripts/run_mcp_agent.py` 可传 `--require-building-review` 明确启用此任务。如果缺少双期路径或必要服务，该次请求会失败并记录原因。预算是上限，候选复验和翻转补证需要比直接交付更多的调用。上述验收对普通案例给出 14 次工具预算，另有两例刻意将预算缩小到 1 次和 5 次。

原始调用、JSON、Markdown 及 mask 位于本机 `outputs/mcp-route-tests/<运行号>/<用例运行号>/` 或工具在记录中返回的路径。可用 `scripts/validate_module_routes.py --audit-run <运行目录>` 对照已有文件复核，无需调用模型。公开证据保留用例、工具顺序和产物摘要。[修复前基线](../module-routing-20261130/README.md)
