# T16：官方 COLD 密集历史回顾分析

工具 `rs_cold_detect_historical_breaks(analysis_manifest, output_dir)`，能力资源 `rs://capabilities/cold_monitor`。真实调用官方 **pyxccd1.1.1 `cold_detect_flex`**，不是S-CCD或手写趋势替代。使用六个光学波段，没有给Sentinel-2补造热红外通道。与标准七通道COLD的输入和自由度不同，不声称两配置数值相同。

来源：[官方仓库](https://github.com/Remote-Sensing-of-Land-Resource-Lab/pyxccd)、[官方包1.1.1](https://pypi.org/project/pyxccd/1.1.1/)、[API文档](https://pyxccd.readthedocs.io/en/stable/api/pyxccd.ccd.html)。固定wheel、Python包装及原生Windows扩展hash见 `UPSTREAM.json`；原Apache-2.0许可保留在 `LICENSE.upstream`。

## 输入

首版处理**一个像素/代表点的密集历史**，不处理整幅影像。普通双期RGB和稀疏年度序列不能直接复用这个工具。

顶层 `analysis_manifest`、`output_dir` 必须绝对路径；清单中的数据和策略引用可相对清单目录。示例 `RS-Dataset/mcp-smoke/t16/analysis_manifest.json`：

- `schema_version="0.1"`、`task="historical_cold"`。
- `identity` 必须声明非空 `pixel_id,sensor,processing_level`；`bands` 固定为 `blue,green,red,nir,swir1,swir2`；`units="reflectance_scaled_10000"`。不同传感器数据需事先保证光谱与辐射可比，不能将SAR、原始DN或未注明尺度的值填入。
- `spatial_reference` 为 `unreferenced_point` 加稳定 `source_id`，或者 `raster_pixel` 加CRS、6参数可逆仿射变换、从0开始的row/column。未取得坐标时不伪造坐标。
- `series_path` 指向安全NPZ，恰有整数数组 `dates[N]`、`values[N,6]`、`qa[N]`，48–28000个观测。dates为Python ordinal公历日，不是Unix时间、YYYYMMDD或MATLAB多1的datenum；必须严格递增，无重复/隐式排序。
- `qa` 必须已经转成cfmask：0晴、1水、2阴影、3雪、4云、255填充；不能直接传QA60等位掩码。可用观测0/1的光谱值严格在0与10000之间，填充/无效值应由QA标记。源观测不被静默删、排序或合成。
- `as_of` 是ISO截至日期，之后的观测一律拒绝，避免未来信息泄漏。历史分段本身仍是回顾分析，允许利用截至日期内的后续观测；不报告在线发现延迟。
- `policy_path` 指向命名的未校准实验策略，`policy_sha256`须与文件相同。首版门槛为至少48个可用观测、730天历史；这是工程入口门槛，不保证每条序列都足够拟合。TMask一基索引固定2=green、5=SWIR1，其余p_cg/conse/gap_days/lam和轨迹间隔完整记录。

## 输出

每次创建唯一run目录，返回公共 `InferenceResult`：

- `native_segments.npz`：原COLD结构数组及波段名，`allow_pickle=False`，没有模型pickle。
- `segments.json`：每段起止、断点、公历日期、观测支持、原始category/change_prob、6波段8项系数、RMSE和幅度。
- `trajectory.csv`：每30天（策略可改）输出分段拟合反射率。只在原模型 `t_start..t_end` 内预测；缺口和模型支持外的日期保持空值、model_supported=0，不跨段插值或外推。
- `breakpoints.csv`：原断点、0–100的原生支持、幅度与有条件的经验解释编码。
- `result.json`：输入hash、策略hash、实际包版本、设备、源数据身份与限制。

原category表示模型过程/质量与系数数量，不是森林类别。`change_prob`是原生算法支持值，**不当作独立校准的正确概率**。100支持对应原连续观测确认规则，不等于真实事件已经人工确认。

有100支持且有后续拟合段时，调用官方 `getcategory_cold_flex`（NIR=3/red=2/SWIR1=4，零基索引）。其land disturbance/regrowth/afforestation仅作为**未验证光谱经验假设**返回，不能由此确认毁林原因、森林范围、造林或恢复成功。它还利用后续段，不能当实时事件解释。

## 已有验证

23项专用检查通过，包含稳定季节曲线0断点、一次持续台阶1断点、两次相反台阶2断点；包装结果与官方直接调用结构数组逐项相同。默认合成480期、463个可用观测，检测到2010-01-12；两次台阶另有2015-01-10。它们只验证可控构造上的数值响应，不是实际森林精度。

另外复用了已在T07审计的作者公开农业点502期观测，完整回顾得到1段、0确认断点。原数据处理级别仍为未核实，没有事件GT；不冒充森林事件验证，也不是作者灵活5波段加EVI教程配置。数据准备记录和原CSV来源hash随清单保留。

专用报告在 `reports/mcp-t15-t18-20261129/t16`。真实MCP协议由公共客户端另验，不能用Python直接调用结果代替协议证据。

## 环境与剩余分支

独立 `mcp_services/cold_monitor/.venv`：Python3.11、MCP1.30.0、NumPy2.0.2、官方pyxccd1.1.1。与T07版本一致但环境隔离，不向原Conda环境安装包。CPU算法，无神经权重和GPU要求。

```powershell
.\work\mcp-tooling\bin\uv.exe sync --directory .\mcp_services\cold_monitor --frozen
.\mcp_services\cold_monitor\.venv\Scripts\python.exe -B .\scripts\make_cold_fixture.py
.\mcp_services\cold_monitor\.venv\Scripts\python.exe -B -m unittest discover -s tests/mcp -p test_cold_monitor.py -v
```

在线新增观测继续走既有T07 S-CCD；本工具不保存在线监控状态。年度LandTrendr/GEE条件分支尚未实现，没有发起GEE认证/导出。整图批处理、真实森林事件/恢复日期GT、时间误差与跨地域泛化仍待后续验收。
