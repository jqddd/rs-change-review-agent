# T11–T14 首版工具与MCP服务

四项各有独立uv环境、锁文件、算法实现、清单输入、合成样例和能力资源，沿用公共 `InferenceResult`。目前累计14个服务、15个工具。原Conda环境保留；原DeepSeek/Lagent入口没有自动切换为MCP，也未新增自主调度策略。

## 四项实际能力

- **T11 / ChangeOS-r18**：双期1024×1024 RGB uint8 GeoTIFF、事件日期和显式有效区，输出建筑定位与0背景/1未损/2轻损/3重损/4毁损/255无效的等级图。严格使用官方v0.2 TorchScript任务权重及对象级投票。当前只有RGB分支，没有接入光学-SAR的MMBDA备用分支。工具 `rs_changeos_assess_building_damage`，资源 `rs://capabilities/changeos`。
- **T12 / SAR一般变化**：对显式校准、极化、轨道/几何一致的双期SAR计算有符号dB变化；线性功率先转换，dB直接相减。固定阈值或Otsu结合最小dB门槛，输出变化候选、增强/减弱方向和有效区。常数、低方差及样本不足时显式回退，不强制分出变化。它不判断变化原因或建筑语义，也不读取原始SAFE/NISAR HDF。工具 `rs_sar_detect_general_changes`，资源 `rs://capabilities/sar_change`。
- **T13 / IRG-McS**：通过本机MATLAB R2024a和作者原始图割MEX，运行官方超像素/鲁棒图/MRF异构变化流程，返回类无关Mask和双向/融合差异图。首版只接受已配准、全有效、边长32–512像素的GeoTIFF裁片，缺测直接拒绝。需要MATLAB、Image Processing及Statistics工具箱和原MEX。工具 `rs_irg_mcs_detect_heterogeneous_changes`，资源 `rs://capabilities/irg_mcs`。
- **T14 / FC-Siam-diff**：使用新核实的13波段L1C OSCD公开复现权重（来自smile-research研究组，非原FC-Siam作者发布），按整场景统计归一化后处理96×96窗口，输出城市变化概率、候选和有效区。包含B10，L2A不能填零替代；原计划10波段配置与S1/S2融合仍待补。工具 `rs_fc_siam_diff_detect_urban_changes`，资源 `rs://capabilities/fc_siam_diff`。

完整算法契约、来源和限制分别见 `algorithms/changeos/README.md`、`algorithms/sar_change/README.md`、`algorithms/irg_mcs/README.md`、`algorithms/fc_siam_diff/README.md`。

## 调用方式

四个工具统一使用两个绝对路径参数：

```json
{
  "analysis_manifest": "D:/AIProjects/Change-Agent/RS-Dataset/mcp-smoke/t11/analysis_manifest.json",
  "output_dir": "D:/AIProjects/Change-Agent/outputs/mcp-t11"
}
```

T12/T13/T14分别换成对应的`t12/t13/t14`清单。每个任务的数据结构与物理单位不同，不能仅替换任务名字而复用另一任务清单。

输出每次创建唯一子目录；GeoTIFF保留CRS、仿射变换和NoData，T14还包含窗口偏移。Mask的255表示无效，不可把所有非零值都当变化。错误返回MCP `isError=true`，不伪造成功结果。

项目 `.codex/config.toml` 和两个客户端示例已登记四项。T11/T14的 `RS_DEVICE=auto`，可固定`cpu`或`cuda`；T12/T13为CPU。T13还登记本机MATLAB和原图割路径，迁移机器时需改路径并重新验证许可证/工具箱/MEX。配置重载后客户端才能发现新工具，没有声称本对话热加载已完成。

## 环境和迁移

单个环境重建示例：

```powershell
.\scripts\setup_mcp_services.ps1 -Service changeos
```

可替换成`sar_change`、`irg_mcs`或`fc_siam_diff`。该脚本只建立Python环境；不会安装MATLAB/工具箱或自动准备原生MEX。T13的原依赖恢复方法见其README与 `algorithms/irg_mcs/prepare_runtime.py`，原生GC包保留自己的许可。

T11/T14任务权重集中在 `RS-Weight/changeos`、`RS-Weight/fc_siam_diff`，运行时检查固定hash，不联网下载，不接受任意权重替代；T12/T13不需要神经网络权重。

## 无需API Key的验证

四项专用检查按各自环境运行：

```powershell
.\scripts\run_mcp_checks.ps1 -Scope t11-t14
```

也可单项`-Scope t11`等。部分输出契约检查采用显式mock，真实原算法和任务权重推理的证据单独保存。

四项真实MCP协议验收：

```powershell
.\work\mcp-tooling\bin\uv.exe --directory .\mcp_services\fc_siam_diff run --frozen --no-sync python ..\..\scripts\validate_manifest_mcp_services.py --server t11-t14 --device cpu --repeat 2 --timeout-seconds 600
```

只测试一个服务时，把`--server t11-t14`改为`changeos`、`sar_change`、`irg_mcs`或`fc_siam_diff`。T11/T14可另外用`--device cuda`；MATLAB第一次启动需要时间。不要把整个 `tests/mcp` 放进一个环境运行。

验证目录为 `reports/mcp-t11-t14-20261129`。四项样例均明确标记合成；流程成功、数值/源代码一致性和真实场景精度属于不同验收，本次不报告真实灾害、SAR或城市变化精度，也不报告Agent调度收益。
