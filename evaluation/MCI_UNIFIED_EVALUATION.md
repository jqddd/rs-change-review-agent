# MCI 六模型统一评估补充（2026-11-23）

本轮补入当前仓库原始 MCI 部署，保留原五模型精度和扰动结果；六模型成本在新窗口重新串行测量。报告输出独立目录，不覆盖旧报告。

## 对齐方式

- 复用冻结的 LEVIR-MCI 官方测试列表 1,929 对及同一 180 对受控扰动；输入、标签、名字、顺序和协议均以 SHA256 绑定。
- MCI 先对原始三类 logits 做 argmax，再把 class2 建筑映射为二值1；class0 背景、class1 道路映射为0。没有改模型为二分类，也没有对 road/background 合并概率后重新判别。
- 保留原 RGB 归一化及原生256输入，batch1 FP32，2 CPU线程，关闭TF32，3次预热，逐次CUDA同步，无TTA、resize、阈值选择或后处理。
- 全部当前 encoder、encoder_trans、caption decoder 模块在 GPU 驻留；检测仍运行原 encoder_trans 完整前向，包括 caption neck，但不调用 decoder.sample。模型显存包含 caption decoder。
- detect计时包含读图、验证、预处理、模型前向和CPU掩膜返回，排除权重加载、预热、GT、指标、日志、写PNG和LLM。三类全局MIoU与Caption质量指标不在本次建筑检测比较内。
- 同一固定分层60对上，六模型分别在独立进程连续串行测量；该分层短测耗时分布不代表整个1929工作负载分布。

## 与原脚本的等价性和兼容记录

`mci_adapter.py` 限定导入原数值模型代码，完整载入当前模型所有张量；不修改 `Multi_change/predict.py` 或模型数值实现。它跳过会被完整覆盖的初始 ImageNet 权重读取，用 `MCI_model.pth` 的 encoder 字典严格覆盖所有 encoder 状态。

当前 encoder 176、encoder_trans 966、decoder 52 个状态张量都有匹配权重。encoder_trans checkpoint 总共 1,908 键，比当前源码多 942 键；原 predict.py 使用 strict=False 忽略这些键。适配器显式记录它们的名字、数量、元素数、前缀，过滤后对当前模型严格加载，拒绝 missing 或 shape mismatch。结果代表当前仓库实际可运行部署，不声称所有 checkpoint 张量都参与计算或已复现原论文全部架构细节。

`original_parity_audit.json` 保存六个实图样例（建筑、无标注变化、仅道路及建筑样例的三种扰动）与原 Change_Perception 的预处理和建筑掩膜一致性。该抽样等价性验证结合完整张量加载检查；不能解释为对所有可能输入的形式证明。

## 复跑

在仓库根目录，使用现有 change-agent 环境，无需安装或升级依赖：

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
python -B -m evaluation.extend_mci
python -B -m evaluation.mci_parity
python -B -m evaluation.mci_worker --model mci --suite clean
python -B -m evaluation.mci_worker --model mci --suite stress
python -B -m evaluation.six_model_benchmark
python -B -m evaluation.mci_caption_cost
python -B -m evaluation.six_model_report
```

避免并发运行GPU任务。准确率断点续跑显式加 `--resume`，只有相同源码、权重、协议、补充说明和运行环境才允许继续；新的成本结果拒绝覆盖。`extend_mci` 对已有导入文件/部署说明只接受内容相同的情况。记录根目录为 `work/mci-unified-eval-20261123`，源码快照和独立审计一并保存；报告位于 `reports/six-model-suitability-20261123`。

Caption工具耗时由独立附录测量，保持原生成流程；不能并入检测器排名或当作Caption质量评估。

## 解释边界

这是同一建筑变化场景的固定部署评估。LEVIR-MCI 与 LEVIR-CD 有数据来源关系，部分检测器的训练样本/地理重叠未排除，本批测试已多次被查看，不是独立域外盲测。模型间补漏、新增误检和固定OR/AND只是离线诊断，不能据此调参后仍把本批作为独立测试，也不能代替独立保留数据上的固定流程/规则/Agent对照。
