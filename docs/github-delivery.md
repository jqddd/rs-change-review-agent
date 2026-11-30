# T01–T18 算法库 GitHub 交付说明

本次交付包含18个独立MCP服务、20个工具的算法代码、固定依赖、测试、数据构造脚本、来源许可记录、输入契约、使用说明和已有验证记录。T07有初始化/更新两个工具，T18有自动/单点两个工具。入口见 [服务总览](mcp-services.md)。

## 包含的范围

- T01–T05：建筑、道路、混合地物、语义地类及森林变化。
- T06–T10：Dynamic World产品转变候选、S-CCD在线点监测、SAR淹没候选、dNBR及BBUnet滑坡。
- T11–T14：ChangeOS建筑损毁、SAR一般变化、原MATLAB IRG-McS、13波段FC-Siam-diff城市变化。
- T15–T18：高光谱CVA、COLD历史点时序、原CloudCompare M3C2、AnyChange类无关自动/单点候选。

这些是已验证的首版配置，不表示所有增强/融合/年度/三维语义分支已经完成，也不代表真实场景精度或自主Agent调度已经验收。能力范围以各算法README和MCP能力资源为准。

## 新增提交不包含的本机资产

权重、数据集、虚拟环境、下载缓存、CloudCompare便携程序、MATLAB/图割本机依赖、临时推理输出、本机 `.codex/config.toml` 均不随本次新增提交上传。既有历史提交中的文件沿用原仓库。本机密钥和其他未提交工作不纳入本次发布。

`RS-Weight`、`RS-Dataset` 和原生依赖需要按对应README另行取得。源码来源、权重URL及SHA256保留，许可证文件按原实现保留。`reports/mcp-*` 保存验证摘要/协议和选定检查日志；其中本机绝对路径用于追溯，不意味着文件已随仓库交付。

## 迁移到其他电脑

1. 按 `scripts/setup_mcp_services.ps1` 建立各服务锁定的Python环境；不要向同一个环境混装所有依赖。
2. 依据算法README准备权重、真实输入或重新生成合成样例。T13需要可用MATLAB/工具箱/MEX，T17需要原CloudCompare程序。
3. 修改 `configs/mcp/codex.example.toml` 或 `servers.example.json` 中的本机绝对路径，再合并到目标客户端配置并重载。这里的示例保留了验证机器的D盘路径。
4. 运行对应批次的专用检查和真实MCP验收，命令见 [T03–T05](mcp-t03-t05.md)、[T06–T09](mcp-t06-t09.md)、[T10](mcp-t10.md)、[T11–T14](mcp-t11-t14.md)、[T15–T18](mcp-t15-t18.md)。

原DeepSeek/Lagent入口不会因为新增MCP文件就自动改用这些服务。真实数据精度、调用选择策略及固定流程对照仍是独立工作。
