# T18 AnyChange 验证

- `weight_audit.json`：官方SAM ViT-B来源、375MB文件完整性、实际314状态项及固定SHA256。
- `native_cuda.json`：第一次真实官方自动/单点运行，作为早期原生证据；最终MCP结果在总目录协议报告。
- `checks/test_anychange.py.log`：25项契约检查。显式mock仅用于数据/候选/缓存/错误输入检查，不冒充SAM模型或精度。
- 总目录 `protocol_primary.json`：最终GPU自动两次与单点一次，越界和缺参均拒绝。
- 总目录 `protocol_anychange_cpu.json`：主线程预载后CPU自动两次与单点一次，真实SAM/AnyChange均通过。
- `summary.json`：最终CPU/GPU耗时、并集差异和能力范围。

合成形状输入256×256，自动返回3个类无关候选、并集4221像素；当前单点返回0个候选。没有语义/变化GT，不报告准确率，空候选不等于没有真实变化。分数保留原负余弦，候选允许重叠，不作为对象栋数。

每次前后清理缓存，自动不会忽略点字段，单点使用原图0基xy与显式before/after。只接受全有效且已对齐的光学RGB GeoTIFF；不提供SAR/高光谱、缺测修复或确定语义。
