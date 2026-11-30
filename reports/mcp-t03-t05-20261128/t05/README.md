# T05 Forest-Chat 森林变化工具验证

实现：`algorithms/forest_change/inference.py`、`mcp_services/forest_change/server.py`。独立 uv 环境和锁文件已安装、生成。工具只提供森林变化检测推理，未接入训练、测试或描述生成。

## 来源与完整权重

- 官方源码仓库 `JamesBrockUoB/ForestChat`，固定 revision `9df0cd3b13ab281e6db292947e4499b9c26f11b8`，数值文件来自 `Multi_change/mci_model`，未修改 vendor 原文件。
- 官方森林专用权重 `JimmyBrocko/Forest-Change@073e430c5a39482c0e92cefff7023ee286820d2b/Forest-Change_model.pth`。
- 文件 1,070,220,142 字节，SHA256 `15e9b59706654d93990479078f5a1f2243617efa8891022643436856814c849c`，已与官方 LFS 对照。
- 当前 encoder 176、encoder_trans 966、decoder 52 个状态张量全部严格匹配加载，缺失/尺寸不匹配/多余 neck 张量均为 0。
- 发布文件包含 Adam、StepLR 和 NumPy metric 对象。只有完整文件 SHA256 精确匹配后才允许 full checkpoint 反序列化；训练状态不使用、不暴露。额外元数据键写入 provenance。
- 未发布的词表映射没有伪造。描述分支仅按权重矩阵的276词/42序列长度构建，以严格载入并保持完整驻留；不调用 caption forward/sample。

## 真实功能检查

- CPU 与 RTX4060 GPU 均严格加载并完成真实森林样例推理。
- 样例 Mask 尺寸256×256，uint8，标签0/1，前景4797像素。
- 该样例 CPU/GPU Mask 相差0像素。
- GPU 上将 device-safe 位置索引方法恢复为官方原方法再运行：logits最大差0，Mask相差0像素。仅代表此样例的兼容性对照，不推断所有输入位级相等。
- 专用单元检查覆盖森林归一化、二类输出拒绝三类/非有限值、输入模式/尺寸拒绝、严格state加载、位置索引及非官方权重在pickle前拒绝。检查记录见 root 汇总。

证据：`cpu_smoke.json`、`gpu_smoke.json`、相应 Mask。

## 公开测试集诊断及边界

从固定 revision 下载作者 test 33对RGB及33张标签，原始480×480文件及源URL/哈希在 `RS-Dataset/Forest-Change/official-test/manifest.json`。

MCP严格接收原生256 RGB文件，因此示例准备属于离线操作：图像以 uint8 OpenCV INTER_LINEAR 缩放到256并保存PNG，标签先非零二值化，再以OpenCV默认INTER_LINEAR对uint8缩放，与核实的官方标签加载逻辑一致。处理记录见 `RS-Dataset/Forest-Change/prepared-test/preparation.json` 和 `RS-Dataset/mcp-smoke/t05/source.json`。

重要区别：官方数据加载器对图像先转换float32再线性缩放；离线PNG准备存在轻微的8位量化差异。因此这次33对结果只作为准备后数据上的功能诊断，不称完全复现官方预处理或论文分数。

- 背景IoU：0.960846。
- 森林变化前景IoU：0.368745。
- mIoU：0.664796。
- 前景F1：0.538808。
- 同图输入构造的无变化负对照仍预测5/65,536个变化像素，保留该误报观察。

详细混淆矩阵见 `published_test_diagnostic.json`。没有据此认定模型具有独立林区泛化能力；公开test可能参与作者模型选择，且数据存在重叠裁片/重复时空来源风险。自然无变化、季节/云影、跨林区与不同尺度等验证尚未完成。

## 能力边界

训练数据主要涉及约30m源尺度热带/亚热带森林覆盖损失。输出为任务域内二值森林变化，不推断树种、因果、单木计数、亚米级精查、恢复或任意语义地类转换。服务不将缺地理参考的像素面积改写为平方米。

实际 root LICENSE 文本为Apache-2.0，而README另称MIT及academic-only，原文件和说明均保留在算法目录，不在本集成中推断更宽许可。
