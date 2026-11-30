# T16 COLD 验证记录

日期：2026-11-29。官方pyxccd1.1.1的 `cold_detect_flex`，六光谱波段，TMask=green/SWIR1，无热红外补零。独立uv环境与T07同版本但不同site-packages，CPU，无权重。

- `tests.log`：23项专用检查全部通过，包含真实原生COLD台阶/稳定对照、包装结果与直接官方调用逐项相同、安全NPZ/CSV、重复输出、输入hash、时间/单位/QA/策略错误拒绝。
- `native_disturbance.json`：480期、463个可用观测，2段、1确认光谱断点2010-01-12。
- `native_stable.json`：同样长度季节序列，1段、0确认断点。
- `native_recovery.json`：构造一次持续改变和一次相反改变，3段、2断点2010-01-12及2015-01-10；不是恢复成功的真实GT验证。
- `native_author_public.json`：作者公开农业点502期原始观测，经已审计的T07六波段准备流程后得到1段、0确认断点。处理级别未核实，没有事件GT。
- `source_audit.json`：固定wheel/原生扩展/Python辅助函数hash、官方来源和数据准备审计。
- `summary.json`：上述直接计算的机器可读摘要。真实MCP协议记录由父任务保存在总验证目录。

原生系数/category/change_prob完整保留；change_prob不是校准置信度，经验扰动/再生/造林只是光谱假设。回顾断点和后续段解释不能当在线实时发现，轨迹只在模型支持内计算。没有整图森林分类、因果解释或年度LandTrendr/GEE实现。
