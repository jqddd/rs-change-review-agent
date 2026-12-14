# DDPM-CD 接入验证记录

## 原测试预处理对齐：2026年12月8日

官方 `ToTensor` 加 DataLoader 产生连续 NCHW 张量。此前适配器由 HWC 转置后直接
构造张量，数值相同但内存排列不同，会改变固定种子下 `randn_like` 的噪声与像素
对应关系。本轮在归一化前显式调用 `contiguous()`，保留原两组权重、三时间步
`[50,100,400]`、FP32 和每对影像 seed=0。下文早期样例的像素数、Mask 和耗时
属于当时版本，不自动作为当前版本的精度证据。

`scripts/evaluate_official_building_baselines.py` 先测校验过的 LEVIR-CD 作者 test
归档全部 128 幅整图对应的 2,048 个无损裁片，再由同一已加载实例测此前冻结的
128 个外部裁片。外部样本用于版本复核，已不是新盲测。原归档中的非标准标签值
保留；计分使用作者整数标签规则，不统一擅自重写标签。

真实影像上比较了原测试变换、原完整 decoder 特征循环与本实现保留特征循环，
同种子、关闭 TF32 并开启确定性 cuDNN 时，4 个同域和 4 个外部样例的 Mask
均逐像素一致。这不等于重建原完整训练、日志与评估环境。完整计分恢复部署精度
选项，并记录其取值。部署的逐图 seed=0 与原测试脚本连续随机流仍有差异，
不能保证逐位复现论文均值。

本轮 36 项原算法/工具回归和 6 项预处理回归均通过。完整数据分数、权重和代码
指纹保存在 [本轮评估目录](../../reports/official-baselines-20261208/full-v1)。
原始测试来源、划分独立性与各配置限制见
[协议审计](../../reports/official-baselines-20261208/protocol_audit.json)。

全量已完成：LEVIR-CD 全部 2,048 裁片 F1 **90.8670%**、IoU **83.2627%**，接近
论文 Table I 的测试 F1 90.91%，但不宣称完全重现原随机流。Table II 的 91.26%
属于验证集，不作为本次测试的目标值。外部 S2Looking 64 裁片 F1 **0.9313%**，
Sion 64 裁片 F1 **2.3735%**。原域正常、外部低分的现象在修正后依然存在。
[原作者论文](https://arxiv.org/html/2206.11892v3#S5.T1)
[全量汇总](../../reports/official-baselines-20261208/full-v1/ddpm_cd/summary.json)
[版本掩膜对照](../../reports/official-baselines-20261208/full-v1/version-comparison.json)

## 以下为历史版本记录

更新日期：2026-11-19。开发分支 `feat/ddpm-cd-tool`，公共基线
`eb54e664ab55c7eae6c69e3422de8ceeb620e4ec`。

## 已完成

- 官方最小推理源码、MIT LICENSE、固定commit与逐文件来源记录已保存。
- 独立推理和Lagent工具分离，模型源码放在models目录；不改公共Agent核心。
- 明确两组权重、decoder特征、三时间步与官方预处理；不运行训练/日志服务。
- 现有change-agent环境可导入；未安装或升级依赖。
- `python -m unittest discover -s tests -p "test_ddpm_cd*.py" -v`：12项全部通过。
- 独立推理和 Agent 示例的直接脚本、`python -m` 四种 `--help` 入口均通过；直接脚本也在项目外工作目录验证。

测试分层：

1. 官方小型随机 UNet + GaussianDiffusion + 三步变化头真实前向，输出shape正确。
2. 全特征与仅保留指定槽位的特征，检测头logits逐位一致。
3. 固定噪声种子可重复，执行后恢复NumPy与Torch状态，包括异常路径。
4. 完整默认网络仅meta构造：扩散391,048,067参数，检测头46,405,126参数。
5. ActionExecutor JSON参数、独立目录、单通道0/1标签、可视化和运行记录。
6. 文件缺失、错误尺寸/通道、推理/写文件失败返回正确错误状态。
7. tensor权重严格加载、module前缀、ZIP mmap及旧格式fallback的兼容检查。
8. 双权重懒加载复用、官方同名文件的不完整大小检测。
9. 使用脚本化LLM验证ReAct调用和结果回传，不代表真实DeepSeek自主选择。

## 真实权重验收 2026年11月19日

两份文件均已由用户浏览器下载，文件大小与官方发布项一致，真实严格加载通过。
本机 SHA256 仅用于固定实际使用文件，不是官方发布的校验值：

- 扩散权重：`fbc657dad536ec4ee7a43599d9d6f497d68dda7ebff49fa6d3af66f3432d56df`。
- LEVIR 三步检测头：`ed871000590ca88986b33b568705782643f4e972cb3374a28c35cb120e55197c`。

环境：Windows、Python 3.9.25、PyTorch 2.1.2+cu121、RTX 4060 Laptop GPU，
总显存约8188MiB。使用FP32、batch=1、RGB 256×256、seed=0、decoder、t=[50,100,400]。

实测通过项：

- 默认两份权重加载成功，所有参数和buffer均已从meta实体化，两个模型均为eval。
- 演示A/B输出22,455个建筑变化像素；A/A输出0个。
- LEVIR-MCI `test_000001.png` 无标注变化样例输出0个；
  `test_000004.png` 建筑变化样例输出12,409个。
- 四组样例logits尺寸均为1×2×256×256且全部有限；标签为256×256 uint8、仅0/1。
- 演示A/B额外连续运行3次，固定种子下Mask逐位相同。
- 同一真实预训练网络、相同种子下，保留完整decoder特征与当前仅保留指定槽位的
  实现，logits最大绝对差为0，Mask逐位一致。这是特征保留策略的对照，
  不能等同于独立重现原官方完整测试程序。
- 通过真实 `ActionExecutor` JSON调用 `ddpm_cd`，状态SUCCESS，
  单通道标签、红色可视化与result.json均成功保存；工具Mask与独立推理逐位相同。
- 模型实例复用成功；缺失输入返回ARGS_ERROR。

当前部署参考成本：

- 首次模型加载加两份权重SHA256计算约2.98秒。
- 完成上述样例推理后，演示额外3次重复的耗时为1.195、1.156、1.174秒，平均约1.175秒/对。
  计时含文件检查、预处理、六次UNet特征前向、检测头及CPU Mask回传；
  不含模型加载、哈希、文件输出或LLM调用。这只是少量演示重复，不是完整性能基准。
- 当前正式推理与工具路径峰值PyTorch已分配显存2693.9MiB（约2.63GiB），
  峰值reserved为2920MiB；完整特征对照分配峰值3303.9MiB。
  这些数字不含其他进程和驱动等全部设备开销，不能当作nvidia-smi总显存用量。
- 结论仅限当前单模型、FP32、batch=1、256×256配置在本机8GB GPU可运行，
  未验证多个模型同时驻留或更大影像。

本地原始记录（推理产物不提交Git）：

- `output/validation_20261119_94add3bf/validation.json`
- `output/validation_20261119_94add3bf/smoke_examples.png`
- `output/validation_20261119_94add3bf/tool/ddpm_cd_7f782137d8c54267858c1d4f8dbb2e81/result.json`
- 验收脚本：项目根目录 `work/validate_ddpm_real_20261119.py`。

## 尚未验收

真实DeepSeek端到端调用、多工具联合运行、完整数据集精度、置信度校准、
多种噪声种子的统计波动及独立官方测试程序的完整输出一致性均未验证。
此次4组样例是运行验收，不能据其判断数据集IoU/F1或宣称复现论文分数。

本分支仅包含DDPM-CD接入，不包含SNUNet算法提交。
权重、临时下载文件、推理产物和本机缓存不纳入提交。
