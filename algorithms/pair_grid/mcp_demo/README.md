# 成对影像与坐标 · 本地 stdio MCP

`grid_inspect` 检查两期网格；`grid_tile` 成对切块并生成批次清单；`grid_predict_tiles` 调用已安装的 TinyCD 环境处理全有效块；`grid_restore` 校验批次并回填。跳过块为 255，0 表示无变化。

在本文件所在目录执行（PowerShell，Python 3.12）：

```powershell
uv sync --locked --python 3.12
$py = (Resolve-Path .venv/Scripts/python.exe).Path
& $py client.py
```

客户端配置：command 填上面 $py 的绝对路径，args 只含本目录 server.py 的绝对路径。服务端参数使用本机绝对路径；产物以文件路径返回。client.py 会列出工具及输入输出 schema。单次真实调用使用 `& $py client.py 工具名 参数.json`，参数文件按对应输入 schema 填写。

模型动作还需在客户端的服务 env 或当前 PowerShell 设置 TINYCD_DIR（团队 feat/tinycd-tool 检出中的 algorithms/tinycd）和 TINYCD_PYTHON（其已安装的独立 uv 环境解释器）。权重放在 TINYCD_DIR/pretrained_models/levir_best.pth。其余动作无需模型。

### 协议验证

从团队 feat/bit-tool 分支 algorithms/bit/samples/A 和 B 取得同名 test_77_0512_0256.png；按团队 feat/tinycd-tool 分支的 TinyCD 示例取得原始 0/1 mask_label.png。将这三条绝对路径设为 $a、$b、$mask，再执行：

```powershell
& $py verify.py $a $b $mask
```

验证客户端通过 stdio 初始化、列出工具、实际调用，并对照 Python 原始结果，同时检查异常输入或业务状态。检查的是接口和复现一致性；Agent 自主选择动作需要在具体宿主中另外评测。

依据：[学长的团队集成提示词](https://github.com/jqddd/rs-change-review-agent/blob/feat/common-baseline/docs/mcp-integration-prompt.md) 与 [Anthropic mcp-builder](https://github.com/anthropics/skills/tree/main/skills/mcp-builder)。服务按业务入口和依赖划分，方法与阈值作为参数，模型复用自己的运行环境。
