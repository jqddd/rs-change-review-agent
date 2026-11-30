# 模块一：双时相影像与坐标

输入是按 R、G、B 排列的三个 uint8 波段。优先采用 T1 网格，GeoTIFF 按元数据用最近邻协调网格，统计所需波段在两期的共同有效区。内容配准由模块三检查。普通 PNG 需要调用方确认像素网格一致；无有效区元数据的普通 RGB PNG 按整图有效读取。

在仓库根目录使用 Python 3.12：

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
$tool = 'algorithms/pair_grid'
& $py -m pip install -r "$tool/requirements.txt"
& $py "$tool/test_pair_grid.py" -v
& $py "$tool/pair_grid.py" inspect A.png B.png
& $py "$tool/pair_grid.py" tile A.png B.png run/tiles --pixel-aligned
```

TinyCD 实际推理需要团队已有 TinyCD 环境、代码目录和 levir_best.pth。下面的两个变量指向本机已有安装；使用新的输出路径。

```powershell
& $tinycdPython "$tool/handoff.py" run/tiles/manifest.json run/predictions $tinycdDir
& $py "$tool/pair_grid.py" restore run/tiles/manifest.json run/predictions run/result.tif
```

每次切块生成独立批次 ID。窗口按原图像素列、行偏移与宽高记录，边缘补齐不占原图坐标。每块记录 valid_pixels、padded，图像和有效区 PNG 带批次、位置、角色；检测端写回带相同身份的预测。普通无身份标签或跨批次混用会被拒绝。原型时期的任务需要重新切块。输出 GeoTIFF 中 0 表示未变化，1 表示变化，255 为 NoData。coverage.json 提供逐块状态和跳过原因。

TinyCD 只接收全有效的 256×256 图块。部分有效块或补齐块整块跳过，因此其中真实但未检测的像素也被标为 NoData。其他支持边缘的检测后端可以通过 write_tile 输出标记为 prediction 的二值 mask，并按 manifest 的有效区回填。输出目录和输出文件必须使用新路径。

### 验证记录

- 513×509 非方形数据的切块、打乱顺序回填与原像素逐点一致；验证缺块、重复块、混入同名异批预测和失效时不留下成品。
- 投影栅格验证一个像元的网格偏移、单波段 NoData、有效黑像素，以及输出 T1 地理参考。
- 合成测试验证全有效块调用检测器、补齐块和部分有效块跳过，以及 0 和 255 的区别。
- 本地真实 CPU 推理：将团队 BIT 样例 test_2_0000_0000 与 test_77_0512_0256 左右拼接构造两块测试。完整上下文的第二块与现有 test_77 TinyCD mask 逐像素一致（11916 个变化像素）。另取第二块左 128 列保留，右半用零填充，仅作为对照运行检测器；共同范围的预测由 3066 个变化像素变为 0。该差异反映输入上下文敏感性。发布策略跳过此边缘块，回填结果右侧 128 列全部为 255。CI 使用无权重的几何与交接回归测试。
