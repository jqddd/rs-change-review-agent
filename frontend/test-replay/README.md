# 测试问答回放页面

读取已保存的真实 Agent 验收记录，展示完整用户问题、实际 MCP 调用参数、工具返回、最终回答、输入图像和结果产物。支持场景筛选、搜索、分步回放、原始记录查看和单例 Markdown 导出。页面不调用 DeepSeek，不执行算法，不读取 API Key。

## 离线演示

解压离线包后，用 Chrome 或 Edge 打开 `index.html` 即可。请保留 `data.js`、`app.js`、`styles.css` 和 `assets` 的相对位置。离线包已包含 30 个用例的记录和小型产物，无需 Python、联网或 API Key。

## 本机服务与记录更新

在 CMD 中一行启动：

```cmd
D:\AIProjects\Change-Agent\agent_runtime\.venv\Scripts\python.exe D:\AIProjects\Change-Agent\scripts\run_test_replay.py
```

浏览器打开 `http://127.0.0.1:8765`。如端口占用，命令末尾追加 `--port 8766`。终端按 Ctrl+C 停止。

默认数据源为项目内 `reports/agent-routing-full-20261201/final_summary.json`，每个用例都指向其实际 `agent_result.json`。累计 30/30 包含先前记录的断点复用；多数非 RGB 输入为合成或受控样例。结果不能解释为真实场景精度或独立盲测选路准确率。

导出器仅打包摘要、工具输入清单直接引用且位于本项目内的文件，不暴露整个项目目录。服务仅绑定 127.0.0.1。TIFF 输入使用现有 anychange 服务环境中的 rasterio、NumPy 和 Pillow 生成 PNG 展示副本，不加载模型或修改输入。RGB 保留原通道；SAR/光谱波段标明显示拉伸；多波段数据提供组合图和全部波段；概率产品提供最大概率地类着色和图例；辅助有效区/水体图同样可查看。AnyChange 点提示有单独的坐标标记副本。原始 0/1 标签 PNG 可能接近黑色，观察结果时优先看彩色预览。

S-CCD/COLD 的输入是点时序、M3C2 的输入是点云，本身没有二维原始图片，页面明确说明并保留数值文件路径。拒绝用例的输入可从与原问题完全匹配的当前测试定义恢复，界面标明此来源且不声称工具已执行。MAT/NPZ 等不伪造成照片。输入预览来自本机当前被引用文件，不是新的检测或真实场景精度验证。

生成的 `data.js` 和 `assets/` 不进入 Git。如只需生成后双击 HTML 查看，可以运行 `scripts/build_test_replay.py`，然后打开本目录的 `index.html`；页面无 CDN、npm 或额外前端依赖。

更新测试后可指定另一个结构相同的汇总：`run_test_replay.py --summary <summary.json绝对路径>`。页面是已有记录的回放界面；实时交互执行需另接 Agent 后端。
