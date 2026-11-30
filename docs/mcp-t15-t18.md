# T15–T18 首版工具与MCP服务

四个新服务提供五个工具：T18分别暴露自动与单点查询。项目累计18个独立uv服务、20个工具；原Conda环境保留。它们覆盖不同数据类型，不能把所有输入都转换成双期RGB。

## 本批能力

- **T15 高光谱CVA+Otsu**：输入同传感器/谐调身份、相同波长/FWHM及尺度的双期反射高光谱，明确共同good-band及排除波段、质量和物理单位。首版300–2600nm，输出CVA幅度、多波段有符号差异、候选Mask及有效区。Otsu带明确未校准floor和退化处理，无语义类别或神经权重。工具 `rs_cva_detect_hyperspectral_changes`，资源 `rs://capabilities/hyperspectral_cva`。
- **T16 官方COLD历史回顾**：真实调用pyxccd1.1.1六光谱flex API，对一个像素/代表点的密集日期/QA时序拟合原生分段、断点和支持范围内的轨迹。原生支持值与经验扰动/恢复提示不作为校准概率或已确认毁林原因。在线更新继续走T07；年度LandTrendr/GEE、整幅森林图处理未实现。工具 `rs_cold_detect_historical_breaks`，资源 `rs://capabilities/cold_monitor`。
- **T17 原M3C2几何变化**：本机项目目录中的官方CloudCompare便携版与M3C2插件，处理已配准、同参考系/米单位的两期XYZ点云。输出点索引/原始XYZ、距离、原生LOD95、显著性和无效标记，不输出二维Mask、语义类别、对象类别或可靠体积。工具 `rs_m3c2_detect_geometric_changes`，资源 `rs://capabilities/m3c2`。
- **T18 官方AnyChange+SAM ViT-B**：对同网格、全有效的256×256光学RGB GeoTIFF生成类无关候选Mask集合，可自动或通过带时相的原图单点查询。分数为负余弦匹配，不是校准概率；候选数不是真实对象数。工具 `rs_anychange_detect_candidates`、`rs_anychange_query_point`，资源 `rs://capabilities/anychange`。

完整清单和算法边界分别在 `algorithms/hyperspectral_cva/README.md`、`algorithms/cold_monitor/README.md`、`algorithms/m3c2/README.md`、`algorithms/anychange/README.md`。

## 统一调用入口

四个服务的工具均接收两个绝对路径：

```json
{
  "analysis_manifest": "D:/AIProjects/Change-Agent/RS-Dataset/mcp-smoke/t15/analysis_manifest.json",
  "output_dir": "D:/AIProjects/Change-Agent/outputs/mcp-t15"
}
```

替换为`t16/t17/t18`对应清单即可调用相应工具，但清单数据内容和物理单位不能互换。T18单点工具用 `t18/point_manifest.json`，点要求 `x=列,y=行`、0基原256图坐标、temporal=`before/after`。自动工具不接受带point的清单。

输出采用公共 `InferenceResult`，含唯一run目录与绝对artifact路径。T15/T18输出GeoTIFF与安全NPZ/JSON；T16输出安全NPZ、JSON与时序CSV；T17输出点级CSV、原CLI结果/参数/日志及JSON。T17无对应或支持不足为255无效，距离NaN保留；不能把它当作未变化。空候选/未确认断点也不自动成为已确认的无变化。

项目 `.codex/config.toml` 与两份客户端配置示例已登记。T18可用 `RS_DEVICE=cpu/cuda/auto`，其余三项是CPU工具。客户端需重载配置才能发现新服务；原DeepSeek/Lagent入口没有自动改为MCP，没有新增自主调度策略。

## 环境和原生依赖

单项Python环境重建：

```powershell
.\scripts\setup_mcp_services.ps1 -Service hyperspectral_cva
```

可替换为`cold_monitor`、`m3c2`、`anychange`。各服务依赖和锁文件独立；COLD使用NumPy2.0.2/pyxccd1.1.1，与其他NumPy1环境隔离。共享D盘下载缓存，不共享site-packages。

T18官方SAM权重在 `RS-Weight/anychange/sam_vit_b_01ec64.pth`，约375MB，按固定hash受限加载；不训练、不在线下载。T15/T16/T17不需要神经任务权重。

T17原生便携包在 `work/t17-implementation`，已核对官方MD5并实际验证M3C2。没有系统安装。迁移机器时按 `algorithms/m3c2/README.md` 用 `prepare_runtime.py` 恢复原包、保留许可并重新验证；Python环境准备不代替原生程序准备。SiameseKPConv语义增强仍需匹配任务权重或训练。

## 无需API Key的验证

专用检查按各自环境运行：

```powershell
.\scripts\run_mcp_checks.ps1 -Scope t15-t18
```

也可单项`-Scope t15`等。部分I/O与缓存检查采用显式假预测，真实原算法/SAM运行证据单独保存，不能混当精度。

四项真实MCP验收，T18用GPU，其余三项仍用CPU：

```powershell
.\work\mcp-tooling\bin\uv.exe --directory .\mcp_services\anychange run --frozen --no-sync python ..\..\scripts\validate_manifest_mcp_services.py --server t15-t18 --device cuda --repeat 2 --timeout-seconds 600
```

只测T18 CPU：

```powershell
.\work\mcp-tooling\bin\uv.exe --directory .\mcp_services\anychange run --frozen --no-sync python ..\..\scripts\validate_manifest_mcp_services.py --server anychange --device cpu --repeat 2 --timeout-seconds 600
```

CPU上的SAM会明显慢于GPU，请保留超时余量。MCP服务在主线程完成惰性依赖和线程池初始化，再处理工作线程推理。测试脚本会额外执行T18单点和越界拒绝，并检查候选集合与并集；也会检查M3C2的原点索引、坐标、NaN和255无效标记。

本次运行记录在 `reports/mcp-t15-t18-20261129`。默认四项均为合成/受控输入；T16额外使用作者公开点时序。真实场景精度、类别与原因解释、年度路线、多类3D语义和Agent调度收益均需另行验收。
