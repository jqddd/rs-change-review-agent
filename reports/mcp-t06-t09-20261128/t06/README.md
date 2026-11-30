# T06 实现与验证

完成离线Dynamic World多期概率时序策略及独立uv/MCP服务。未取得或尝试使用用户GEE凭据，没有在线认证/导出验收，也未运行DW TensorFlow网络。

实际功能输入为带CRS/10m affine的合成16×16九概率GeoTIFF：两窗各3个日期、匹配6至8月季节，显式valid masks。策略名称/数值/hash均被记录，校准状态为experimental_unvalidated。

- 13项专用检查通过：长期crop→built、收割裸地、短暂built、原有built、云和观测不足；策略hash不匹配、季节不匹配、后窗日期混入前窗、复用文件、概率和异常/NaN、经纬度误作米、同尺寸仿射错位、大缺测间隔、前窗合成不受后窗数值影响、run隔离和输入不变性。
- 官方MCP SDK实际stdio初始化/工具发现/outputSchema/只读能力资源成功。
- 缺失manifest实际返回isError=true。
- 两次正常run实际输出16候选像素、32无效/不足像素，0/1/255标签、NoData255、CRS EPSG32649和10m transform均核验。所有输入文件与策略hash未改变。
- `stdio_protocol.json` 为独立探针证据，`generic_cli_protocol.json` 为 root 通用清单型客户端在本服务上的验证结果。

这些是合成输入上的数学/契约与部署证据，不是实际DW数据准确率，也不能证明永久用途转换。仍需真实已导出产品、独立区域转换GT、季节/持续性规则校准及自然农业负例验证。
