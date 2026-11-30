# T06 stdio service

工具 `rs_dynamicworld_detect_crop_conversions(analysis_manifest, output_dir)`，资源 `rs://capabilities/dynamicworld_transition`。

独立uv环境、真实GeoTIFF计算，CPU-only。本服务消费**已导出的多期Dynamic World九概率**，不消费RGB、不做TensorFlow推理或在线GEE请求。输出实验性的crop→built候选，不能认定永久/法定用途。

算法、manifest、策略、空间/NoData和验证边界详见项目 `algorithms/dynamicworld_transition/README.md`。

从项目根目录启动：

```powershell
.\work\mcp-tooling\bin\uv.exe --directory .\mcp_services\dynamicworld_transition run --frozen --no-sync python server.py
```

正常情况下此命令等待MCP输入，不会展示网页。客户端应使用stdio协议调用，不应向stdin输入普通聊天内容。
