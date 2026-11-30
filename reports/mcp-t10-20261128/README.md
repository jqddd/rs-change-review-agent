# T10 BBUnet 实现与验证记录

任务于2026-11-28启动，2026-11-29完成最终验收。目录沿用启动日期。

已实现新增滑坡的本地推理和stdio MCP服务。工具为 `rs_bbunet_detect_new_landslides`，输入清单和输出目录均使用绝对路径；能力资源为 `rs://capabilities/bbunet`。独立uv环境、锁文件、客户端配置、样例和运行文档均已提供，原Conda环境未修改。项目累计10个服务、11个工具；本次没有实现LLM自主调度。

## 实际模型和来源

使用作者官方Drive发布的 `bbunet_r18.pt`（140,937,574字节），不是SSL4EO编码器预训练文件。完整下载经过分段范围/长度、ZIP CRC和SHA256检查，原文件保留。

实际checkpoint确认 BBUnet/ResNet18、12个S2 L2A波段、256裁片、1个logit通道、432个状态项、35,167,128个参数。安全运行副本仅包含张量，逐张量与原任务checkpoint相同，通过 `weights_only=True` 和 `strict=True` 加载。后端固定hash，不接受随机权重或不完整载入。

源码固定到官方commit `ce34d3ac02b80d4db7e542203b7e534649a46352`，保留MIT许可。官方原源码与本地工厂的432状态项及forward检查完全一致，最大logit差0；该架构检查使用随机输入，单独标注为结构等价，不作为任务效果。

## 验证证据

- `checks/test_bbunet.py.log`：**27项输入/输出契约检查通过**。覆盖波段顺序、显式scale/offset和单位、半角坡向编码、缺地形/QA拒绝、平地未定义坡向、日期、坐标、10m网格、NoData、阈值相等边界和输出不覆盖。部分输出契约检查使用显式mock，不代替下述真实模型验证。
- `protocol_cpu.json`、`protocol_cuda.json`：官方MCP Python客户端分别在CPU和RTX4060上各成功执行两次真实任务权重推理；每种设备各有两次预期错误输入。核查输入未变、输出唯一目录、GeoTIFF坐标/仿射变换/NoData、公共结果schema和实际设备。
- 同一设备重复运行Mask一致。CPU/GPU这张样例的二值Mask也一致；概率最大绝对差约 **0.000151**，不是逐值完全相同。详细数值保存在 `summary.json`，不能据一张样例推断所有输入数值一致。
- 合成输入65,536像素，其中65,338有效、198无效；真实模型在默认阈值下两种设备均得到1,091个候选像素。**合成扰动区域不是滑坡GT，该数量不是准确率或召回率。**
- `inspector.json`：官方MCP Inspector根据配置实际发现T10工具与schema。
- `manifest_discovery_regression.json`：扩展后的公共客户端对T06–T10五个清单服务完成发现与错误输入回归，全部通过；没有重复执行旧任务的完整推理。
- `weight_download.json`、`weight_audit.json`、`safe_conversion_check.json`：官方权重来源、文件hash、完整性、张量不变与受限加载证据。
- `model_equivalence.json`：源码结构及forward等价证据。
- `original_environment_unchanged.json`、`environment_setup.log`：原Conda关键包版本未变，T10独立环境可按锁文件复用。

## 当前边界

输入为同一10m投影网格的双期12波段S2 L2A及已准备的高程、坡度、坡向和质量掩膜。三个物理地形层按作者公式编码为四个模型通道；坡向使用pi/360半角，不能换成常见pi/180。输出为滑坡概率、候选Mask（0/1/255）、有效区和可追溯记录。

当前没有用户真实滑坡数据或事件GT。默认0.5是未校准工程阈值；没有真实事件精度、完整负例误报、小滑坡召回、跨事件泛化或Agent调度收益验收。不执行自动下载、云检测、配准、重采样、地形派生或整图切块。无效输入在归一化后填0并在输出屏蔽，其感受野附近的有效像素仍可能受影响。

配置已登记，客户端仍需重载；未声称本对话已热加载T10。使用说明见 `docs/mcp-t10.md`，完整算法契约见 `algorithms/bbunet/README.md`。
