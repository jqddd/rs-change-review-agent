# 数据、指标与可复核范围

## 593 对图的同条件对照

两组使用同一批 1,186 张 RGB 影像。固定顺序由匿名编号加盐后按 SHA-256 排序。每条请求提供完整的两期影像和一条中文目标。五种目标各有六种预设问法，数据源之间不传递上下文。两个综合地物来源使用相同的六种问法。原图像像素没有重复，交换两期次序也没有重复图对。可查看 [输入审计](metrics/input-audit.json)、[原始文件重建记录](metrics/sources.json) 和 [构造代码](pairs.py)。

|原始来源|原网格|图对数|母图数|标注和抽样范围|
|---|---:|---:|---:|---|
|[RB-SCD](https://github.com/AeroVILab-AHU/RB-SCD/tree/5c10492c426912c2b3cf022282bc11a68918f061/dataset_samples)|256|25|25|仅保留同编号三件齐全的公开预览图，排除未配对的 4723 和 4732。非黑转换为正类，不能代表完整测试集|
|[DSIFN-CD](https://huggingface.co/datasets/EVER-Z/torchange_dsifn-cd/tree/5778c47e62fe767ad7c8b186871b0773f244bdc5)|512|48|48|公开测试文件中按固定顺序选取的综合地物二值变化|
|[SYSU-CD](https://huggingface.co/datasets/ericyu/SYSU_CD/tree/fa1aa2f7a050b015a03417b2ac45c34506c031b8)|256|48|48|首个公开测试分片中按固定顺序选取的综合地物二值变化|
|[SECOND](https://zenodo.org/records/15479555)|512|20|20|来自 test 清单。主比较读取变化范围，前后地类图和转换图另行核验|
|[JL1-CD-Trees](https://huggingface.co/datasets/JimmyBrocko/JL1-CD-Trees/tree/60a648583f839778ad32a51df232eb62c5b218ef/images/test)|256|332|83|每张 512 像素母图切成四块，不重叠、不插值。按树木覆盖变化标签评分|
|[CLCD](https://huggingface.co/datasets/ericyu/CLCD_Cropped_256/tree/be19071d5be3919f995dd903c7ff90ec6872c9d8)|512|120|120|按[项目原程序](../source/scripts/prepare_clcd_cropped_pairs.py)还原四个公开测试切块，比较耕地转换范围|

共 344 个母图编号。图像尺寸列给出正方形边长，单位为像素。事前用固定方式选样。公开测试划分、原始网页样例、训练同域或相邻地区均有可能，无法保证预训练过程没有见过同一地区。不得据此宣称零样本泛化。

林地标签来自 JL1-CD-Trees。项目接入的 [Forest-Change 模型说明](../source/algorithms/forest_change/README.md) 采用不同的原始数据和预处理尺度。主比较对所有模型使用同一原位窗口。另有 83 张整幅缩小后的检查，仅检验分辨率和上下文变化对固定输出的敏感性，不能据此切换主测试口径。

### 指标与对照

- 按数据源汇总真阳性、误报、漏报和真阴性。前景 F1 为 `2TP / (2TP + FP + FN)`。两个综合地物来源先等权平均，再对五种目标等权平均。微观 F1 则合并所有像素后计算，容易受图像大小与前景量影响。
- 同尺寸的合法通用控制臂在 256 上使用 BiFA-SYSU、ChangeFormer-DSIFN、MCI-Road、ForestChat，在 512 上使用 BiFA-DSIFN、BiFA-CLCD、MambaSCD-SECOND。七个模型分别产生真实原始输出。交叉配成 12 项每种尺寸固定一个模型的策略，比较后选最强项。单项服务实际每对图调用一个检测器。所有固定输出采集才需要 2,184 次推理。
- 固定任务表获得正确任务类别，256 综合地物在两种模型表间取表现更好者，其他位置使用对应专用模型。每种尺寸的投票方案需要全部候选模型。关键词规则按原问题运行，漏答计入覆盖率。固定策略与 Agent 使用同一目标真值，无论选中什么模型，都不按测试标签更换单幅图的结果。
- 每次重抽时只在同一来源内部有放回抽母图，所有策略共用一份抽样和母图对应的全部窗口。每次重新选择最强固定组合，重复 5,000 次取 2.5% 和 97.5% 分位。该区间只反映现有来源内图像抽样的变化。图像总数、问题种数和泛化到新区域的证据不能互相替代。
- 若同网格输出缺失，报告共同样本的质量和覆盖量，另把漏答的全部像素都判错计算极端下界。需复核的输出只要真实并有效，就进入掩膜质量比较，并从自动完成数中分开。单个样本无正类且全为负时不设 F1 为 1，其误报仍进入数据源汇总。
- 有具体目标时，用户明确要求道路、森林、耕地等不同内容。通用问题对照将这些信息移除。除了综合地物两组，具体任务标签不能覆盖通用请求的全部地表变化，重合度只反映两者是否一致。

## 四类扩展数据

|来源|数据情况|适用范围|
|---|---|---|
|[Kuro Siwo](https://huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-Webdataset/tree/6c04bdb6cab5018638778963cbeff8e1a4de1963)|73 组三期 Sentinel-1 观测|首个测试分片前 128 MiB 中能核对日期、原区域和同轨覆盖的记录。标签 2 为洪水，3 与无效区不计。常年水体单列|
|[HLS BurnScars](https://huggingface.co/datasets/ibm-nasa-geospatial/hls_burn_scars/tree/1864285e25010d346a842e4f068b1a1d4248ed6d)|作者测试划分 120 景单期六波段观测|55 景来自训练清单出现过的地理瓦片，65 景对应的瓦片未在训练清单中出现。单景火烧与双期 dNBR 分开|
|[GBMT-SLID](https://zenodo.org/records/17853584)|Emilia 一个事件的 4 个合格窗口|真实双期 Sentinel-2、地形信息与滑坡清单，按有效交集评分。四个窗口属于同一场灾害|
|[OSCD](https://rcdaudt.github.io/oscd/)|10 个城市共 297 个原生 96 像素窗口|按第一期地理上下文还原 13 波段影像，窗口不重叠。边界不足整窗不加入|

补充数据采用各自的有效像素和原始工具输出。每个任务单独列出按目标交付的请求数量、实际可评分数量和像素质量。来源与波段无法互换，因此不把它们合进 RGB 主指标。

## 18 类功能验收

18 条真实主请求、17 条换问法、2 条额外操作、6 条反例共 43 条。没有足够语义真值的场景只报告模型是否执行、工具和文件是否符合目标、是否需要复核。反例用于检查错误需求或输入能否被拦下，不能把拒绝算成影像精度。复用同一输入的换问法是意图测试，不能当作独立图像。

其他来源包括 [AVIRIS](https://aviris.jpl.nasa.gov/dataportal/) 的双期高光谱观测、[pyxccd](https://github.com/Remote-Sensing-of-Land-Resource-Lab/pyxccd) 的时序样例、[Schneeferner](https://zenodo.org/records/10003575) 的点云，以及 [IRG-McS](https://github.com/yulisun/IRG-McS) 对应的异构影像任务。完整输入和预期操作见 [missions](protocol/missions)。仅运行底层算子的另外两组标注诊断保存在 [component_diagnostics](component_diagnostics)，不计为端到端精度。
