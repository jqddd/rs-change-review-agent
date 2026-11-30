# T09 dNBR 验证

合成数据清单：`RS-Dataset/mcp-smoke/t09/analysis_manifest.json`。32×48像素、20米投影网格；已知构造得到90个候选像素、1494个有效像素、42个无效像素。

`../checks/test_dnbr.py.log` 中14项检查通过，覆盖指数方向、scale/offset、零分母、NoData/质量掩膜、光谱波段、时间、处理级别、坐标网格和实验策略等。四服务真实 MCP 报告 `../all_protocol.json` 中有两次成功的T09运行及错误输入拒绝；官方 Inspector 工具发现见 `../inspector_rs-burn-change.json`。

输出为连续 NBR、未乘1000的 dNBR、候选 Mask 和有效区。Mask采用0=未达候选阈值、1=候选、255=无效。默认0.2是未校准工程阈值，不是USGS严重度分级。当前未以独立火灾数据评估精度，也不判断建筑毁损或火灾病因。
