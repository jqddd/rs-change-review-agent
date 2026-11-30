# 场景 C 模块一至七 · MCP 服务注册表

服务 ID 对应一个 stdio 服务；模块是分类，可多对一。catalog.json 是可版本管理的团队初始清单。SQLite 保存本机增删改查结果；导出的 JSON 只含本清单的服务，可用于支持 mcpServers 的客户端。

| 模块 | 服务 ID | 作用 |
|---|---|---|
| 1 | pair_grid | 检查、切块、批次推理交接、回填 |
| 2、3 | quality_registration | 质量检查、错位检查、平移配准 |
| 4 | preprocess | 亮度匹配、去噪、锐化 |
| 5 | tinycd、bit、changeformer、snunet、ddpm_cd、mci | 六种模型后端；MCI 同一服务也提供描述 |
| 6 | change_review | 翻转证据、候选复核 |
| 7 | change_statistics | 统计与报告 |

### 初次部署

1. 从团队仓库取得各服务。catalog.json 中 branch 指向含实现的业务分支，dir 指向该分支里的服务目录。每个服务按其 README 执行 uv sync --locked 并准备所需权重。
2. 创建 roots.json，格式为服务 ID 到该服务的仓库检出根目录的映射，例如 {"bit":"D:/repos/bit"}。相对路径相对于 roots.json。TinyCD 和 MCI 的模块目录、解释器由映射推导；引用同一运行时不会注册第二个服务。
3. 在本目录执行以下命令。所有命令使用同一工作目录，或在子命令前显式传 --db 文件路径。

```powershell
python manage.py init
python manage.py list --module 5
python manage.py get mci
python manage.py verify --roots roots.json
python manage.py export --roots roots.json --out scene-c-mcp.local.json
```

verify 在每个服务自己的环境中实际启动 server.py，要求 tools/list 与清单逐项一致。export 生成独立的模块一至七配置文件，请将 --out 指向专用文件。更新已运行客户端通常还需重新加载其配置。

### 日常维护

- 增：按 catalog.json 内单条记录的格式保存 entry.json，执行 `python manage.py add entry.json`；在 roots.json 配置该服务位置。
- 删：`python manage.py remove 服务ID`。若其他服务依赖其运行时，应先更新依赖方。此操作移除注册记录，保留算法、权重与代码。
- 改：`python manage.py update entry.json`。同一 ID 更新工具名、模块归属、来源分支或目录。若要同步给队友，还需把经过评审的变更写回团队种子 catalog.json。
- 查：`list`、`list --module N` 或 `get 服务ID`。
- 变更后重新 verify、export 并重载客户端。事务拒绝重复服务 ID、服务目录、重复工具名和悬空运行时依赖。相近任务的不同模型保留独立 ID。

运行 `python test_manage.py` 回归检查 CRUD 与冲突回滚。服务发现与算法效果是不同的验证；具体推理/处理对照见各模块 README。
