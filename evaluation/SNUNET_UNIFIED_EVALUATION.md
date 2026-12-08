# SNUNet C16 统一评估补充（2026-11-23）

本次是对既有四模型评估的追加，不覆盖原始协议、预测或报告。

## 评估对象与范围

- SNUNet 使用 `levir_c16`：Open-CD LEVIR-CD 建筑变化权重，基础通道数 16；不是旧 CDD C32 通用变化权重。
- 原图使用官方 LEVIR-MCI 测试列表的 1,929 对图像，原生 RGB 256×256。
- 正类为标签第一通道的 255（建筑变化）；128（道路变化）按本次建筑任务计作负类。先全局累积 TP/FP/FN/TN，再算前景 IoU/F1/Precision/Recall。
- 扰动使用原协议固定的 60 对图像，每个标签组各 20 对；只变换 B，分别为右下各 4 像素错位、GaussianBlur(1.5)、RGB 高斯噪声 σ=10，共 180 对。每个扰动对照同一 clean60，不与完整 clean1929 混比。
- 五模型耗时在新的同一时间窗口串行重测，每模型独立进程、相同 clean60、3 次预热、batch1 FP32、CUDA 同步、2 个 CPU 线程、不筛除慢样本。此分层短测的耗时分布不代表完整测试集分布。
- 计时包含适配器读图、输入校验、预处理、GPU 推理及 CPU mask 返回；不含权重加载、标签、指标计算、写结果和 LLM。显存为 Torch 的峰值 allocated/reserved，不能等同整机资源或纯网络速度。

## 新增入口

- `extend_snunet.py`：复制原协议及旧四模型 clean 证据，保存逐文件来源 hash；追加 SNUNet 部署说明。
- `snunet_worker.py`：复制冻结的计时/评分循环，固定 C16 profile、转换权重 SHA256、协议摘要；保存逐图 CSV、预测 NPZ、分块和运行身份。
- `five_model_benchmark.py`：串行重测五模型 clean60 成本，校验源码、权重和运行环境与准确率评估一致；新预测必须逐像素等于对应全量评估预测。
- `five_model_report.py`：验证预测、标签、逐图混淆矩阵、分组和成本身份，输出独立五模型报告。
- `write_five_canvas.py`：从已验证结果生成交互对照。

原 `core.py`、`worker.py`、`prepare.py`、`benchmark.py`、`analyze.py` 保持冻结。新 worker 另有部署补充文件，旧协议摘要保持不变。

## 运行

在仓库根目录、既有 `change-agent` 环境中依次运行，避免并发占用 GPU：

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
python -B -m evaluation.extend_snunet
python -B -m evaluation.snunet_worker --model snunet --check-only
python -B -m evaluation.snunet_worker --model snunet --suite clean
python -B -m evaluation.snunet_worker --model snunet --suite stress
python -B -m evaluation.five_model_benchmark
python -B -m evaluation.five_model_report
```

新结果根目录为 `work/snunet-unified-eval-20261123`，报告为 `reports/five-model-suitability-20261123`。准确率断点续跑须显式加 `--resume`；输出身份不符则拒绝继续。新成本测量拒绝覆盖已有结果；重测应使用新的 `--base`，放入相同 prepared/准确率证据并保留来源。准备入口只用于本次固定基线，不应修改已运行的源码或部署补充后再强行续跑。

## 解释边界

这是固定部署在当前建筑变化任务上的适用性与受控扰动测试，不是各论文官方成绩复现。C16 使用原生 256 tile，与 Open-CD 官方整图 1024 测试设置不同。LEVIR-MCI 与 LEVIR-CD 具有数据来源关系，尚未排除训练/地理重叠；本批测试已被多次查看，不能称为盲测或跨域泛化证据。

模型间的漏检互补、误检代价及固定 OR/AND 组合只作离线诊断。它们不等于 Agent 已学会调度，也不能替代独立数据上的“固定流程 / 规则调度 / Agent 调度”对比实验。本次不选阈值、不调参、不训练路由器。
