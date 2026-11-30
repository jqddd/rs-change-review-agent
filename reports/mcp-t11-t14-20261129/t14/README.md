# T14 多光谱城市变化验证

使用公开OSCD复现的13波段FC-Siam-diff任务权重，来源与通道核验见 `algorithms/fc_siam_diff/checkpoint.json`。不是原作者权重，不是计划中的10波段模型，也没有S1/S2融合。

- `checks/test_fc_siam_diff.py.log`：最终19项检查通过；覆盖场景统计先于裁窗、QA与NoData统计边界、L1C/B10、通道顺序/索引、原生分辨率、单位/scale/offset、时间、坐标、窗口与退化输入。
- `native_cpu.json`：第一次CPU真实任务权重推理，严格加载143状态项、1,351,586参数。
- 总目录 `protocol_cpu.json`、`protocol_fc_siam_diff_cuda.json`：CPU/GPU各两次真实MCP推理，均通过；输入未变、输出唯一、坐标含窗口偏移，38个无效像素保留。
- `summary.json`：实际CPU/GPU比较与范围。两种设备这张合成样例均输出0个候选，不能作为模型准确率结论。

样例为128×144合成多光谱上下文中的96×96窗口，13个波段已在相同10m网格。每期独立在全部辐射有效像素和通道上计算标量mean/std，QA只筛输出，最后裁窗。没有真实OSCD或独立城市GT评估。
