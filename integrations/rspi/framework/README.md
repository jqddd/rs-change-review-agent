# Scene C · RSPi 53 项交付验收

本目录保存拟交给 [RSPi](https://github.com/hhhjuice/RSPi) 的 MCP 改动。验收期间请把修复和回归用例提交到 `review/scene-c-rspi-final-53`。验收通过后，记录该分支最终通过测试的提交号。以该提交的下列内容递交框架组，权重由网盘单独交付。

| 来源 | 交付到 RSPi 的位置 |
| --- | --- |
| [mcp/scene-router/](mcp/scene-router/) | RSPi 仓库根目录下的 `mcp/scene-router/` |
| [mcp-readme.patch](mcp-readme.patch) | 只更新 RSPi 的 `mcp/README.md` 中的工具登记 |

本页只作验收交接。框架组仓库已有的宿主代码、算法仓库根目录、实验文件、私有配置及运行权重均不随上述目录提交。

## 在独立目录还原接收过程

1. 取得 RSPi 的最新 `main` 并记录提交号。制作本包时的对照基线为 [c5a08f6](https://github.com/hhhjuice/RSPi/tree/c5a08f63fc969b0c199e162c2a03a44e0672614e)。若主分支更新，先记下真实差异。
2. 在干净的框架工作副本中复制表内目录。从 RSPi 根目录对登记补丁先执行 `git apply --check <补丁绝对路径>`，再执行 `git apply <补丁绝对路径>`。如上游表格已变动，保留其他小组的条目，只合入 scene-router 登记行。检查没有修改框架核心。
3. 参照 [部署与验证](mcp/scene-router/DEPLOYMENT.md)、[服务和策略](mcp/scene-router/SERVICES.md) 以及 [Web 附件接入](mcp/scene-router/README.md) 部署。验收分支从 [b1a67c7](https://github.com/jqddd/rs-change-review-agent/tree/b1a67c7b8070dc86e8c26cf83374b9043ddd6f0a) 创建。当前验证过的算法运行源码仍按部署说明单独检出 [06ef4b0](https://github.com/jqddd/rs-change-review-agent/tree/06ef4b05eec1023a373424852a7c8086d009af0c)。后续新增的研究配置和 [裁片说明](../UPLOADS.md) 可用于复验。保持算法工作目录与用户上传目录、框架工作副本分离。
4. 权重已上传网盘。使用交接资料提供的下载方式。已有权重可按 [放置表](mcp/scene-router/placement.csv) 和 [SHA-256 清单](mcp/scene-router/weights/SHA256SUMS.txt) 逐个复用。共 22 份文件。正式 PR 前按框架组要求核定下载信息的登记方式，验收分支不公开网盘访问凭据。
5. 启用统一 Web 入口，保持 `standardBuilding` 为 `false`。按需核准策略。M3C2 须按 [上游安装要求](../../../algorithms/m3c2/README.md) 核对 CloudCompare 主程序与插件。使用真实原始附件验证授权、选模、推理、复核、统计和产物发布。测试资料与运行日志保存在仓库外。

## 验收范围

- 26 项检测与分析和 27 项配套处理，覆盖 T01–T12、T14–T18。配套方法按业务条件调用。
- 建筑检测沿用上游七个后端和原有窗口规则。普通上传不强制指定模型。
- 不开放 T13 及 R057 双期 SAR 新增洪水。保留三期 FloodViT、光学水体检测和 T12 通用 SAR 变化。
- 分开记录真实网页调用、指定后端复验、静态核对、受限未测和失败。修复后重新取出最终提交复测，记录对应提交号、环境、首次失败原因及剩余问题。
