# T07 S-CCD 功能验证

实际安装官方 pyxccd1.1.1 cp311-win_amd64 wheel，原生C算法可运行，无编译/WSL替代路径。源码、wheel、CSV来源与SHA256见 `algorithms/sccd_monitor/UPSTREAM.json`。

真实官方农业CSV共502期。适配为标准六波段后，361期历史观测（166晴空）调用 `sccd_detect`，141期新观测（65晴空）调用 `sccd_update`；两阶段原生模式1、monitoring_ready为true。完整JSON与安全状态在 `native_smoke.json` 和 `native_runs/`。

十项专用检查通过：原生初始化/安全状态恢复/更新逐值一致；正常合成季节无断点、注入持续光谱变化产生断点；以及乱序/重复、浮点反射率误用、晚于as_of观测、历史不足/全云、身份错误/历史重播、冻结策略更改、损坏NPZ和object数组拒绝。测试必须在 sccd_monitor 独立环境运行，旧NumPy1.x MCI环境不含pyxccd。

本服务公开两个MCP工具和一个能力资源，root通用协议验证将补充实际 initialize→update→replay拒绝记录。算法本身是CPU统计时序方法，GPU不适用。

该真实农业CSV不带独立事件GT；原教程为flex/5波段+EVI与trimodal，本次仅适配标准六波段监测。反射率处理级别未在教程核实，明确保留unverified元数据；QA60不代表完整阴影检测。故仅证明官方算法和状态链路可执行，不证明农业异常、物候日期或病因判断有效。

示例策略未经独立农业校准。历史状态为回顾拟合，增量输入可以是批次，报告的断点日期不等于系统实际发出预警的日期；精度、误报、告警延迟与跨地块/年度泛化尚需独立验收。
