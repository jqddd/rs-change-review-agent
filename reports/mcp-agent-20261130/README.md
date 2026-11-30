# Lagent + MCP 集成验收（2026-11-30）

本次为本地框架集成，不是新一轮模型精度或 Agent 择优收益实验。用户选择本次不调用 DeepSeek API，由其之后在终端隐藏输入 Key 完成真实 LLM 验收。

## 实现

复用仓库原有 Lagent ReAct、协议、工具执行器和 ActionReturn，增加动态 MCP 发现/调用、JSON Schema 校验、每轮调用预算、结果回传和证据记录。独立 Agent uv 环境不含 PyTorch，算法依赖继续使用各服务环境。当前为本机 stdio 模式，每次调用后关闭服务以避免多模型驻留。

搭档可分别维护服务与配置，通过 `--extra-config` 叠加标准 `mcpServers` 配置；服务名与工具名冲突会报错。非检测工具支持普通结构化/文本 MCP 结果，不要求生成 Mask。

## 已观察的结果

- 14 项框架行为测试通过，覆盖参数类型/必填/未知字段、固定输出目录、调用预算、未注册/带点工具名、失败观测返回、历史上下文、无调用不能通过强制验收、HTTP 错误与截断响应、独立配置合并等。
- 实际发现全部 18 个服务和 20 个工具。BBUnet 冷启动导入原生依赖超过原先 60 秒，调整为可配置的 180 秒后通过。完整发现记录位于本机 `outputs/mcp-agent-validation/20261130-205359-710c5856/catalog.json`。
- 原 Lagent → 真实 MCP → TinyCD CPU：128×128 错误输入返回错误；随后使用现有 256×256 双期影像成功生成二值 Mask、预览和结果记录。修正动作来自预设测试步骤，不是 DeepSeek 自主规划。
- 原 Lagent → 真实 MCP → dNBR CPU：使用已有合成光谱清单成功输出地理栅格与结果记录。样例不代表真实火灾精度。
- 原 Lagent → 独立测试 MCP：无 Mask 的 JSON 文本结果成功返回并被后续 Agent 步骤读取。这是接口测试服务，不是新增了真实质量检查算法。

三条链路最终均通过，摘要见 `validation.json`，文件哈希和实际输出路径见 `evidence.json`。最终链路运行复用了刚成功取得的发现记录，仍重新执行了所有三个链路测试。

## 命令

```powershell
.\agent_runtime\.venv\Scripts\python.exe -m unittest discover -s tests/agent -p 'test_*.py' -v
.\agent_runtime\.venv\Scripts\python.exe scripts/validate_mcp_agent.py --catalog outputs/mcp-agent-validation/20261130-205359-710c5856/catalog.json
```

在其他机器或重新发现工具时，不传 `--catalog`，会重新连接全部服务。安装与交互入口见 `docs/mcp-agent.md`。

## 未验收的范围

没有使用真实 DeepSeek Key，没有验证自然语言任务的自主选路正确率，也没有在本次逐一重新推理全部 18 个算法。原各算法的分批验证记录仍独立保留。未实现完整质量闭环策略、跨模块配准链路、远程 HTTP 服务、场景精度和固定流程收益对照。
