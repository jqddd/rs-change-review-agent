# 模块二、三 · 质量与平移配准 MCP

共用团队分支 feat/quality-registration-tools 的原算法和独立 uv 环境。工具 quality_inspect 返回亮度和清晰度线索，alignment_inspect 检查相对平移，alignment_register 对齐 T2 到 T1 并写出派生图与 0/1 有效区。低纹理或拒绝处理时保留原算法状态。输入为本机绝对路径，要求整块有效的 256×256 RGB PNG/JPEG。成功写入时输出目录下产生独立子目录。

当整块相似性检查因时相外观差异而未决时，Agent 可调用只读工具 `alignment_verify_rigid`。它使用 OpenCV 在整个对向图块中搜索 16 个局部模板并做反向核验。至少六个相互匹配的地标须覆盖四个象限、支持相同变换，四角位移均不超过一像素才支持原图检测。返回值记录输入路径与 SHA-256、每个地标的定位及匹配分数、拟合矩阵与四角位移。缺少足够地标、低纹理、位移或矛盾均交回 Agent 决定是否转人工。

单窗、配准后重检和整景逐块复核通过工具发现优先选择独立入口 `alignment_inspect_with_local_motion`。此入口将父检查与局部证据合并为一次 MCP 调用，整景基础预算仍为 6 + 2 × 块数，每次独立刚性复核另占一次。旧服务仅提供 `alignment_inspect` 时，Agent 记录父检查结果，涉及已对齐或未知状态时因缺少局部证据转人工。新入口在父检查为已对齐或未知时返回 `local_motion_check`。在间距 8 像素的 16×16 像素窗口内检索 ±12 像素范围，对显著优于原位的局部匹配做反向验证。观察到一致的局部位移时，Agent 将整块交给人工核对。这个检查只能看到有纹理、搜索范围内可辨认的位移，小于窗口的错位、严重外观变化和缺乏纹理的区域仍可能缺少可测依据。

在本目录运行：

```powershell
uv sync --locked --python 3.12
& .\.venv\Scripts\python.exe client.py
& .\.venv\Scripts\python.exe verify.py $before $after
```

验证用团队 BIT 分支 samples/A 与 B 下的 test_77 图对；另外构造已知平移核对派生图及有效区。客户端使用本环境 Python 启动 server.py，传输方式 stdio。
