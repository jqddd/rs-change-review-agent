# 多数据集候选 MCP 服务

本服务将同一运行环境内的多个固定任务候选放在一个 stdio 服务中。算法实现分别位于 `algorithms/`；Agent、MCP 和算法三层独立。服务启动只加载数学库和接口元数据，调用时才加载神经网络及权重。

可运行候选：BiFA-SYSU、BiFA-DSIFN、BiFA-CLCD、WorldFloodsV2 BGRI、FloodViT-KuroSiwo、IR-MAD、C2C。

暂不可运行候选：Landslide4Sense 缺少可获取的官方检查点；BRIGHT 官方检查点与公开建筑解码器不兼容。资源画像明确标记 `available_for_inference=false`；原 Agent 执行器也会拒绝分派这两项。不得把发现接口或预期错误检查通过写成推理通过。

安装：`powershell -File scripts/setup_mcp_services.ps1 -Service multidomain`。

权重：`python scripts/download_multidomain_weights.py`。可使用 `--proxy`，只影响下载子进程。之后使用本环境运行 `scripts/prepare_floodvit_checkpoint.py`，将完整 Python 对象转换为受限读取、哈希固定的张量检查点，并检验与原对象的数值一致性。

各工具的完整输入约定由 MCP JSON Schema、资源画像和算法 `prepare_inputs` 共同限定。分析清单应使用绝对本机路径；清单内部数据引用允许相对清单所在目录。调用时不会联网、训练、缩放、配准或静默补齐波段。

特别注意：

- BiFA-SYSU 输入 RGB256；DSIFN/CLCD 为 RGB512。CLCD 二值结果不含耕地转换去向。
- WorldFloods 输入两期 S2 L1C 蓝、绿、红、近红外物理反射率，独立推理水体/云后计算新增水体候选；不证明洪水成因。
- FloodViT 输入两期灾前和一期灾后224×224 SAR VV/VH GRD 线性功率，保留检查点自己的统计量和夹断值。训练器的通道顺序是灾后、灾前1、灾前2。
- IR-MAD 为2..32个匹配光学反射率波段的无监督光谱候选。统计尾概率不是标定置信度。
- C2C 是 T2 到 T1 的无符号最近邻距离，不提供 M3C2 显著性、体积或毁损类别。

验证与范围见 `docs/multidomain-integration.md`。Windows 下 SciPy 本机扩展需要在 MCP stdio 线程启动前初始化；服务已提前加载数学库，模型仍保持延迟加载。
