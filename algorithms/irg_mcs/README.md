# T13：官方 MATLAB IRG-McS 异构变化

本实现通过独立 Python MCP 进程调用原 MATLAB 算法，未以简化 Python 差分替代 IRG-McS。

官方来源：[IRG-McS](https://github.com/yulisun/IRG-McS)，固定 commit `eec2afce73d9da749034354b7522c69c82c0404a`。`vendor/` 保留原MATLAB辅助函数、原SLIC p-code、demo和Apache-2.0许可，逐文件hash见 `UPSTREAM.json`。`run_irg_mcs.m` 提取原demo计算核心，不运行GT评分或绘图，保留同样的归一化、共分割、MSM特征、adaptiveK、双向差异、迭代MRF及图割。增加了输入/退化数值检查、固定随机种子及MAT文件输出。

## 本机已验证的原生环境

MATLAB R2024a 已安装，MATLAB、Image Processing、Statistics and Machine Learning工具箱许可证检查通过。原 `graphCutMex.mexw64` 可直接运行：官方四节点例子得到cut=22、labels=[0,0,1,0]，不需要重编译。

独立 `mcp_services/irg_mcs/.venv` 使用Python3.11、MCP1.30.0、NumPy1.26.4、SciPy1.11.4和rasterio1.4.4。Python环境只负责数据检查、MAT文件通信和结果写回，不包含替代原算法的实现。算法使用CPU；没有神经权重或GPU要求。

`runtime_verified.json` 是**指定主机的历史验证记录**。其他机器文件存在不代表其MATLAB许可证和工具箱已经验证；每次推理都会在MATLAB内部检查工具箱，并实际调用MEX。

## 图割依赖及迁移

原仓库 `GC.zip` 包含MIT许可证的Anton Osokin wrapper以及GPL许可证的maxflow-v3.03。这里不把该混合许可二进制/源码拷入算法仓库；完整原包及全部许可证在忽略目录 `work/t13-implementation/GC/GC` 本地保存。具体来源/hash见 `UPSTREAM.json`；不能把整个图割包误标为MIT。

在项目根目录显式准备本地包（有原 `GC.zip` 时离线复用；否则从固定官方commit下载，校验hash，不覆盖不同内容）：

```powershell
.\mcp_services\irg_mcs\.venv\Scripts\python.exe -B -m algorithms.irg_mcs.prepare_runtime
```

需要已有MATLAB及相应工具箱。若换机器需要编译，保留包内 `build_graphCutMex.m` 和原源码/许可，使用该机器支持的编译器构建并重新运行原例子。当前固定的是本机已验证Windows x64 MEX；不声称这个MEX可用于Linux/macOS或所有MATLAB版本。

服务配置可用 `RS_MATLAB_BIN` 指定MATLAB可执行文件绝对路径，`RS_IRG_GRAPHCUT_DIR` 指定包含 `graphCutMex.mexw64` 的绝对目录。默认查找PATH中的MATLAB，再查本机路径；缺失时明确报错，不返回伪造Mask。超时会停止本次启动的MATLAB进程树。

## 输入与输出

工具 `rs_irg_mcs_detect_heterogeneous_changes(analysis_manifest, output_dir)`；能力资源 `rs://capabilities/irg_mcs`。两参数都是绝对本地路径，清单内部文件可以相对清单目录。

清单字段：

- `schema_version="0.1"`，`task="heterogeneous_irg_mcs"`。
- `before/after` 各有ISO日期、明确 `sensor`、`modality="optical"` 或 `"sar"`、`bands`列表和显式 `valid_mask`。必须before日期早于after。
- 每个band包含 `path,band,scale,offset,unit`。band从1开始，光学unit=`reflectance`；SAR unit=`linear_power`，必须正值，不接受直接把dB或截图当线性功率。
- 先做存储尺度 `raw*scale+offset`，再调用原 `image_normlized`：光学整幅多通道全局min-max；SAR先原log1p再全局min-max。不是逐通道均值/方差标准化。
- 所有输入为同尺寸、同CRS/transform且已经配准的GeoTIFF，每边32至512像素、每期1至13通道。当前仅接收**整个crop全有效**的输入：任意NoData、非有限值、质量图非1均拒绝，避免用零填充污染全局图。常量影像也因原归一化无定义而拒绝。
- `policy_path` 为有名称的 `experimental` 策略：`method="official_irg_mcs_v2"`、superpixels400至2000且小于像素数的1/4、iterations2至6、lambda0.025至0.1、固定整数rng_seed。必须还满足实际共分割节点足以形成原邻域；退化时返回错误，不能声称所有无变化/常量情形都可运行。

作者建议的superpixels范围为5000至10000，本服务为限制本机计算开销采用较小的实验参数；这是显式受限配置，不是论文参数/精度复现。默认合成样例128×128、400超像素、2轮、lambda0.05。独立真实场景需先验证参数。

输出GeoTIFF保留输入CRS和transform：`mask_label`为最终原MRF的0未变化候选、1变化候选、255无效（当前全有效输入不会产生255）；`difference_forward/backward/fused`为连续差异，**不是概率或语义类别**；另有 `valid_mask` 和 `result.json`。融合DI按原demo执行两方向均值归一化相加，不用它另造阈值替换原MRF Mask。

每次创建独立目录，保留MATLAB输入/输出和日志，记录策略hash、输入hash、MATLAB版本、MEX hash、实际超像素数与耗时。不会自动配准、重采样、下载数据或输出建筑/洪水/毁损等级等语义。

## 验证证据与边界

`reports/mcp-t11-t14-20261129/t13` 保存：最终21项输入契约检查（初次20项后补策略空名称拒绝）；MATLAB/工具箱/MEX探针；原算法合成输入真实运行；桥接与从官方demo提取的原计算核心逐值比较。后者的Mask、两方向DI和融合DI最大差均为0。最终检查日志在 `checks/test_irg_mcs.py.log`。

默认合成fixture在 `RS-Dataset/mcp-smoke/t13/analysis_manifest.json`，通过 `scripts/make_irg_mcs_fixture.py` 生成。该数据得到430个候选像素，仅证明原算法/数据通信/坐标输出可用，没有真实事件GT。另保存原作者Italy BMP示例于同目录 `author_demo`，未将它的未知地理坐标编造为真实投影，也未以该例报告论文精度。

没有独立真实场景精度、阈值/参数校准或Agent调度收益实验。源算法可能在常量、低差异或迭代后无足够未变化节点的输入上退化；本包装通过明确错误暴露限制，不暗中换算法。
