# 七套 M5 部署交接

这是外部模型服务的配置模板和四套增补服务入口。框架组只需按 [网页说明](../../../docs/scene-c-web.md) 接入 Scene C。不要在仓库、上传目录或 RSPi 的项目目录存放模型、真实配置和密钥。

1. 选择本地独立资产目录替代 deployment.template.json 中的 <assets>。将本目录下 week4 的文件按原相对层次复制到该目录，不覆盖已有资产。服务按 __file__ 向上定位根目录，并对适配代码和模型校验 SHA-256。保留原始字节。勿直接执行目录中的历史试验脚本。
2. 基础部署需另备 scene_review、quality_registration、TinyCD、SChanger 和 HybridSiam 的可信 stdio 服务及其依赖。每个 <...> 都要替换成真实值。核查 entry_sha256 和 command_sha256 分别对应实际入口和解释器。服务 cwd、入口、权重均使用绝对路径，Python 环境要装对应模型依赖。宿主为每个作业分配输出目录，不能共用旧作业的结果。
3. 另四套模型共用 week4/local-verification/reference-1217/seven/services/server.py，使用 Python 3.11、MCP SDK、Pillow、NumPy、torch、torchvision 和各后端原依赖。保留 args 中的 scene_expert 选择器。SCENE_EXPERT_WEIGHTS 必须指向对应 checkpoint。七套模型的文件定位、任务范围及预期摘要见模板。权重和上游实现需部署方按原许可另行取得。
4. [适配器](week4/数据域匹配1215/dev/D/seven/adapters.py) 沿用实验目录。X02 需原 SChanger 的 candidate 代码、模型目录和归一化配置。R031 需 week4/peer-eval-1214/src/mcp_services/mci_road 及 mcp-guide 的 Multi_change 代码和词表。B05 需 week3/BANDON-M5对比/扩展模型 下的 run_bandon.py 和 AiTLAS 源码。GZ 使用附带的本地网络定义。适配器中的 R001、X03 为旧离线分支，本服务不调用它们，部署时使用原有独立服务。若没有配套资产，请仅配置已验后端，移除对应的 service 和 backend，勿伪造可用状态。
5. 在外部目录保存部署 JSON，核对文件 SHA-256，按 [选模说明](../../../docs/scene-c-model-advice.md) 配置 screening_deployment 和 references。先核对工具发现、原生 256 双图推理、掩膜类别与支持，再用新网页会话复验。模板不含可执行的本机授权作业。

本次提交未在无资产的新机器验证七模型部署。模型输出是建筑变化候选，广州标签口径仍需复核。
