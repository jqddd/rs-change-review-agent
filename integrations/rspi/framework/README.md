# Scene C 在 RSPi 的 MCP 接入改动

此目录供对照 [算法交付版本 06ef4b0](https://github.com/jqddd/rs-change-review-agent/tree/06ef4b05eec1023a373424852a7c8086d009af0c)。部署时以 [RSPi c5a08f6](https://github.com/hhhjuice/RSPi/tree/c5a08f63fc969b0c199e162c2a03a44e0672614e) 为宿主。此分支没有修改上游调度、算法和框架核心。

## 从哪里看

- [统一入口](mcp/scene-router/README.md) 接收附件与自然语言问题，经宿主核准后调用上游服务。重点看 [附件确认和结果解释](mcp/scene-router/intake.mjs)、[网页扩展](mcp/scene-router/web.mjs) 和 [回归用例](mcp/scene-router/tests/clarification.test.mjs)。
- [建筑入口](mcp/scene-c/README.md) 和 [部署说明](mcp/scene-c/DEPLOYMENT.md) 记录标准建筑后端的配置。统一入口的候选条件见 [服务配置](mcp/scene-router/SERVICES.md)。
- [文件放置表](mcp/scene-router/placement.csv) 仅列依赖文件及核对信息。权重、影像、凭据、运行环境和本机配置都不在此目录中。

## 在框架基线复现

在干净的 RSPi 基线中，把本目录下的 `mcp/scene-c` 和 `mcp/scene-router` 复制到同名路径，保留框架已有的其他服务。在 RSPi 根目录对 [登记表补丁](mcp-readme.patch) 先执行 `git apply --check <补丁文件路径>`，再执行 `git apply <补丁文件路径>`。这会补入两个目录的入口说明。若已有同名接入，请先比较差异，不要覆盖本地改动。

两个目录合计 57 个文件，另有一处框架 `mcp/README.md` 修改。运行时按 [部署说明](mcp/scene-router/DEPLOYMENT.md) 配置独立的算法源码目录，固定在上方的算法交付版本。文档中的相对路径以目标 RSPi 仓库为准。

## 复核范围

保留 17 类任务，T13 未注册，实验工作台不随此次接入交付。此次接入修正了双文件时序确认、缺失日期追问、IR-MAD 失败与未收敛提示与开放类别零候选说明。没有自动替换波段、算法或填造日期。

在上述基线复用已配置的依赖，27 项 Python 和 16 项 Node 测试通过。扩展回归包含程序化确认和合成样本，不能据此认定真实网页大模型已自主跑完所有场景，也不代表每个可选模型已通过验收。

网页用附件和自然提问复验了森林变化与高光谱变化。已补充高光谱与开放类别的任务区别。高光谱样例有产物但未收敛，仅供初筛。遇到附件检查要求澄清时，本轮会阻止工具继续执行。真实开放类别样例仍缺成功检出记录。双期新增淹没需要部署方核准策略，测试配置不应直接用于业务。
