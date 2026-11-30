# T03：ChangeFormerV6－DSIFN 混合地物二值变化

工具名：`rs_changeformer_detect_mixed_changes`。两张已经空间对齐的原生 **256×256 RGB PNG/JPEG** 输入，输出 DSIFN 标注定义下的二值变化：`0=非变化，1=变化`。不输出建筑/道路/森林等逐像素语义类别，不解释“什么地类变成什么地类”，也不区分新增/拆除。

本服务复用现有 `algorithms/changeformer/models` 中的原始网络，不改其文件。经核查网络、原 demo、预处理共 7 个文件与作者固定提交 `afd1b7ed640aa265a2c730de958416ae7356a2f9` 一致（仅标准化 Windows 换行后比较）。

## 真正使用的任务权重

- 来源：[作者 release v0.1.0](https://github.com/wgcban/ChangeFormer/releases/tag/v0.1.0) 的 **DSIFN** ZIP，不能用 LEVIR 建筑变化 checkpoint 替代。
- ZIP：`CD_ChangeFormerV6_DSIFN_b16_lr0.00006_adamw_train_test_200_linear_ce_multi_train_True_multi_infer_False_shuffle_AB_False_embed_dim_256.zip`，985,645,254 字节。
- 取其中的 `best_ckpt.pt`，放到项目内 `RS-Weight/changeformer_dsifn/best_ckpt.pt`。
- 文件大小：492,671,152 字节。
- 本次从官方资产取得的文件 SHA256：`df2bc1e3e48980c6d6f5dfd226eaea38a0a950f62f117b0a0f903f2c9b491330`。
- `backend.py` 在读取 checkpoint 前核对此固定 SHA256，防止误把同架构的其它数据集权重注册为 T03。更换任务权重须显式审计，而非只修改路径。

实际下载利用官方 GitHub asset API 的 HTTP Range，只读取 ZIP 中未压缩的 `best_ckpt.pt` 条目，并核对 ZIP CRC32，未修改 checkpoint 内容。完整来源/校验记录保存在 `reports/mcp-t03-t05-20261128/t03/weight_download.json`。

官方旧 checkpoint 包含 NumPy scalar 类型的训练元信息，torch 2.1 的 `weights_only=True` 无法读取。因此先校验固定文件哈希，再用 `weights_only=False` 读取可信官方文件，仅提取 `model_G_state_dict`；不恢复优化器、不启动训练。模型 **373 个当前张量全部严格加载**，没有缺失、多余或尺寸不匹配的网络权重。

## 独立环境与启动

本目录有自己的 `pyproject.toml`、`uv.lock`、`.venv`，推理在本目录的 uv 环境运行，使用共享下载缓存而不继承其它算法环境。主要版本为 Python 3.11、torch 2.1.2+cu121、torchvision 0.16.2+cu121、timm 0.9.12、SciPy 1.11.4、MCP SDK 1.30.0。

按项目统一安装脚本安装此服务后，客户端启动命令相当于：

```powershell
D:\AIProjects\Change-Agent\work\mcp-tooling\bin\uv.exe --directory D:\AIProjects\Change-Agent\mcp_services\changeformer_dsifn run --frozen --no-sync python server.py
```

采用 stdio，没有 HTTP 地址。`RS_DEVICE=auto/cpu/cuda` 与 `RS_NUM_THREADS=4` 由服务配置设定。显式请求 CUDA 而不可用时会报错。

原生 Windows 的 SciPy 1.11 编译扩展如果在 stdio/AnyIO 读线程启动后首次导入，会在 DLL 加载处阻塞。本服务在主线程启动 MCP 前预导入 `scipy.io` 解决；网络构建和权重仍按首次推理懒加载。该修复已通过真实 MCP CPU 调用验证，不修改上游网络。

三个工具参数与已有服务相同：`image_before`、`image_after`、`output_dir`，均为服务电脑上的绝对路径。输出文件、结构化结果、错误状态沿用项目 MCP 公共契约。能力资源为 `rs://capabilities/changeformer-dsifn`。

## 预处理和推理口径

遵循作者 DSIFN demo：`ChangeFormerV6(input_nc=3, output_nc=2, embed_dim=256)`；`ToTensor` 后使用均值/标准差均为 `[0.5,0.5,0.5]` 的归一化。取最后一级 decoder logits，按两个类别 argmax。服务不隐式缩放、翻转、交换时序或转换通道。

## 本次验收与限制

原生公开样例为 `algorithms/changeformer/samples_DSIFN/{A,B,label}/0_2.png`，已另存到 `RS-Dataset/mcp-smoke/t03`，没有缩放或修改。预处理与作者 eval transform 逐值一致。

- 4 项单元检查通过，覆盖双类 argmax、无效输出、严格权重检查和拒绝隐式缩放/通道转换。
- CPU/GPU 均完成实际权重加载和模型推理。
- CPU 结果与作者仓库中的公开预测图逐像素一致；GPU 仅相差 1/65,536 像素。
- 样例中 CPU 的变化类 IoU≈0.5062、F1≈0.6722；GPU 相近。此数字仅是这个公开 demo 的诊断，**不是独立测试集成绩、跨域效果或任务可用性结论**。
- 使用真实 stdio MCP 客户端验证工具发现、缺失图像错误返回、能力资源和正常 CPU 推理。

完整证据见 `reports/mcp-t03-t05-20261128/t03`。需要在独立混合变化标注数据上继续评估施工、植被、道路等实际业务正类与无变化误报，不能把该工具宣称为覆盖所有遥感变化。

## 来源与许可证

网络来源：[wgcban/ChangeFormer](https://github.com/wgcban/ChangeFormer)，已有源代码目录的 `LICENSE` 保留。上游 `LICENSE` 为 MIT，但 README 同时附有仅研究/非商业用途的文字说明；本接入保留两处原始声明，不扩大第三方授权范围。数据和任务权重来源也应在发布/应用前由使用者核对。
