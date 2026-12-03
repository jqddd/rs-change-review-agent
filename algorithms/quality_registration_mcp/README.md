# 模块二、三 · 质量与平移配准 MCP

共用团队分支 feat/quality-registration-tools 的原算法和独立 uv 环境。工具 quality_inspect 返回亮度和清晰度线索，alignment_inspect 检查相对平移，alignment_register 对齐 T2 到 T1 并写出派生图与 0/1 有效区。低纹理或拒绝处理时保留原算法状态。输入为本机绝对路径，要求整块有效的 256×256 RGB PNG/JPEG。成功写入时输出目录下产生独立子目录。

在本目录运行：

```powershell
uv sync --locked --python 3.12
& .\.venv\Scripts\python.exe client.py
& .\.venv\Scripts\python.exe verify.py $before $after
```

验证用团队 BIT 分支 samples/A 与 B 下的 test_77 图对；另外构造已知平移核对派生图及有效区。客户端使用本环境 Python 启动 server.py，传输方式 stdio。
