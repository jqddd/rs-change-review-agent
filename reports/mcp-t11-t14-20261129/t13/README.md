# T13 原生 IRG-McS 验证（2026-11-29）

采用原MATLAB算法，不是Python复刻。固定官方commit、原辅助函数和SLIC p-code，原MEX在已安装R2024a中运行。

- MATLAB、Image Processing和Statistics/Machine Learning许可证探针通过。
- 原图割四节点例子通过：cut22、labels[0,0,1,0]。
- `native_smoke.json`：128×128光学3通道+SAR正线性功率1通道合成数据，实际400超像素、2轮迭代，原算法产生430个候选像素。完整启动和推理约11.1秒。不是GT精度。
- `native_reference_equivalence.json`：同输入、同参数、同随机种子，桥接与从未修改官方demo中提取的计算核心逐值比较，最终Mask、forward DI、backward DI和fused DI最大差全部0。
- `tests.log`：初次20项独立Python输入契约检查通过，包含单位、scale/offset、日期、网格、缺测拒绝、退化常量、策略、无MATLAB错误和MATLAB字符串路径转义。最终补策略空名称拒绝后21项通过，见 `checks/test_irg_mcs.py.log`。未使用替代检测器假装成功。
- `runtime_preparation.json`：精确hash的原GC包可复现准备，完整MIT wrapper和GPL maxflow许可保留在本地ignored work目录。
- `source_audit.json`、`runtime_audit.json`：来源、逐文件hash和指定主机历史验证。

真实MCP重复调用由公共验收客户端另行记录。首版限制全有效小裁片和较小实验超像素范围，不做缺测填补、配准或语义类别推断，未报告独立真实场景精度。详细契约和迁移说明在 `algorithms/irg_mcs/README.md`。
