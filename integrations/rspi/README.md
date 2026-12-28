# RSPi 多目标变化监测工作台

[场景 C 核心实验代码索引](../../experiments/rspi_core/README.md)按报告页码列出各组实验、离线复算与交付核验入口。

该目录和仓库内的 `mcp_services/cross_scene` 构成变化监测集成。基础版本为 [feat/scene-c-rspi 的 abe86ee](https://github.com/jqddd/rs-change-review-agent/tree/abe86ee746a1716b2ca20590ff0c91e9a8055063)。开发时使用 [RSPi 22e347e](https://github.com/hhhjuice/RSPi/tree/22e347ef7ac6862dd2b60470b88a6f34a03a8924) 和 [Mac 工具服务 413f8c5](https://github.com/jqddd/rs-change-review-agent/tree/413f8c5624bce3c766a50ffda2ae6b39d0b69d55)。两者需独立部署。

- 工作台批次从命令进入 RSPi，通过 MCP 执行原项目的 `run_adaptive`，将中文需求、工具选择、运行产物及核验结果按同一编号关联。多任务评估的目标不包括建筑单项。
- 日常双图任务和多目标实验都取消了独立的 M3 几何复核步骤。保留原始网格、输入适配、质量和交付检查。原有算法及历史代码未删除。只有已对齐的输入适合当前流程。
- [首轮比较](workspace/cross_scene/protocol/MIXED.md)、[新图复验](workspace/cross_scene/protocol/FOLLOWUP.md)、[同序和分项对照](workspace/cross_scene/protocol/PAIRED.md)、[规则对照](workspace/cross_scene/protocol/POLICIES.md) 与 [语言模型附加验证](workspace/cross_scene/protocol/DEEPSEEK.md) 分开登记。18 类接口可用性、九类请求交付、五类光学掩膜精度的分母不同。

## 无网络检查

在仓库根目录使用 Python 3.11 或以上运行以下命令，检查源文件摘要、像素统计、规则分支和费用上界的计算。该检查只需标准库。

```sh
python3 -I -B -S integrations/rspi/prepare_workspace.py --smoke
```

## 在新位置铺设代码

把本仓库放在专用的 `项目根目录/research/实验名/source`。建议首次使用一个空的实验目录。在仓库根目录先执行第一行预览，再执行第二行生成同级文件。程序会检查摘要、拒绝覆盖不同内容，生成的全路径只在仓库外使用。

```sh
python3 -I -B -S integrations/rspi/prepare_workspace.py
python3 -I -B -S integrations/rspi/prepare_workspace.py --install
```

如果另外持有已经核验的前 100 条数值复算包，安装时可追加 `--sample-zip 文件路径`。它会先校验完整 SHA-256，再按白名单读取整数计数和决策，最后独立复算。没有该包时，源码安装和标准库测试仍可用。

## 真实实验的环境要求

代码导出不带运行中的工作台，不含模型、数据、私有环境、工作台会话、账单、授权材料或原始实验目录。复算与真正重新推理的前提不同。

1. 按 [Mac 原生安装说明](https://github.com/jqddd/rs-change-review-agent/blob/413f8c5624bce3c766a50ffda2ae6b39d0b69d55/scripts/mac_port/GITHUB_MAC.md) 在项目根目录的 `Change-Agent-Mac` 创建服务环境。核对所需算法权重和工具。工作台使用 Node 24，脚本从 PATH 查找 Node。
2. 在 `source` 旁单独安装、构建相应版本的 `RSPi`。工作台运行目录为旁边的 `workbench/project`，专用命令扩展位于 `workbench/agent/extensions`。另需建立本机服务配置、模型目录和工作台项目。不要把其他电脑的凭据目录复制到这里。
3. [数据说明](workspace/cross_scene/DATA.md) 列出输入来源。[服务发现](workspace/cross_scene/setup_tools.py) 与 [网关](../../mcp_services/cross_scene/gateway.py) 按实际解释器和文件摘要绑定。先建立当地服务清单和已授权数据，再为新的运行生成并核验相应输入、候选、历史表和摘要。历史评测脚本中保留了当时冻结的批次与哈希，不能将它们直接作为另一台机器的通过凭证。
4. 有效清单就位后可由 `启动本地工作台.command` 打开本地项目，使用 `/rs-agent list` 查看登记问题。原调度、规则、参考信息、单项对照和固定模型通过不同子命令运行。日常命令不持有云端密钥。DeepSeek 是独立的受限补充对照，须由运行者按自己的数据限制、密钥和费用授权另行建立临时会话。源码安装和核算不会打开会话或调用付费服务。

精度结果只能用于相应输入和指标。对照的固定组合只读取影像尺寸，给定正确任务后查表享有额外信息。规则型 Agent 与大模型 Agent 都会根据需求分流。
