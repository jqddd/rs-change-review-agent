# 归档目录校正记录

2026-12-23 19:11 UTC。两次多传感器工作台运行已结束，主批次的语言模型仍在运行。首次联合回读在检查第一份多传感器报告时遇到 FileNotFoundError。工作台已正确发布，校验程序把新增三个批次的回执位置误认为功能验收目录。

只调整 verify_mixed.py 的第 162 行。在既有 mixed 和 control 以外，generic、sensors、sensorcheck 也从 panels 下读取。原先的 all、check 继续从 runs 读取，overview 继续从 metrics 读取。原版完整保留于 archive/analysis-stage/verify_mixed.py。原来的 analysis-stage.json 和全部任务清单保持原样。

|项目|SHA-256|
|---|---|
|登记时的回读程序|55cbd2a2a2ecd0adf4e23968897886fc36725839fd96d968cee2881e013031ca|
|校正路径后的回读程序|6da2a34551b862d7381c9d1eb9512f7bc9ae99ff698635bcc14d9cfa9e0847a1|

final_integrity.py 对登记版和校正版分别验证，并逐字节检查两者仅有这一处差别。没有修改算法、阈值、意图规划、推理、对照、评分公式、重抽方案、样本、标签、预测或工作台任务，无需重跑推理。
