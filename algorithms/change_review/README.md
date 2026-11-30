# 模块六：变化结果复核与后处理

面向已对齐、同一类别的二值标签图。原检测 mask、备用预测、人工标注和有效区可分别指定前景编码 1 或 255。PNG 仅能校验尺寸，调用方负责相同图块、类别和配准。当前不直接接收 MCI 三分类图。

从仓库根目录复现（Python 3.12）：

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r algorithms/change_review/requirements.txt
& $py algorithms/change_review/test_review.py -v
& $py algorithms/change_review/review.py algorithms/change_review/example/request.json --out predict_result/review
```

CLI 返回独立运行目录，含 report.json 和候选图。候选使用 0/1 编码。请求文件内路径相对于请求所在目录。示例只分析合成数据；将 mask.path 替换为自己的预测，并确认编码与有效范围。可单独选用以下工具。

| 用途 | 输入或选项 | 输出与含义 |
|---|---|---|
| 找可疑图斑 | mask，size，connectivity | 所有前景连通域、面积、像素框、是否低于面积阈值。距离变换给出域内提示点，供局部查看。bbox 为左、上、右、下，右和下不包含。 |
| 小区域筛除 | methods 中的 sieve | Rasterio 调用 GDAL Sieve。小于阈值的栅格区域可被邻域类别替代，前景和背景都可能改变。 |
| 去除小前景 | remove_specks | scikit-image remove_small_objects 仅删除低于阈值的前景分量。 |
| 填封闭小孔 | fill_holes | 连通域分析只填小于阈值且不连到外部或无效区的背景分量。三种方法都从同一初始 mask 独立生成候选。 |
| 概率不确定度 | probability：同网格单通道浮点 NPY | SciPy 熵，单位 bit；保存逐像素熵图及每片均值。无效像素在图中为 NaN。不能从硬标签恢复真实概率。 |
| 预测分歧定位 | peer：与 mask 格式相同的路径与编码对象 | 全图异或分歧图、前景 IoU/F1、图斑内分歧比例和外扩 4 像素框的局部 IoU。共同无前景时 IoU/F1 为 null。 |
| 翻转一致性 | tinycd_evidence.py | 对前后图同步水平翻转，将预测翻回原坐标。输出原预测、阈值前的概率与翻转结果，可作 peer 使用。 |
| 候选质量评估 | reference：独立人工标注 | 统计每个候选修正和改错的像素数、IoU/F1 与基线。quality 的 improved/regressed 按总错误数变化定义。无标注时为 unverified。所有输出均为候选，保留原始结果。 |

用团队 TinyCD 环境运行 tinycd_evidence.py，依次传入含 inference.py 的 TinyCD 目录、两期 256×256 RGB 图、尚不存在的输出目录。它复用团队模型、归一化和 levir_best.pth。输出 probability.npy、mask.png 和 flipped_peer.png。应在测试时核对基线版本；该适配器依赖团队 TinyCD 当前的 Python 接口。

### 实测质量

固定 size=16、八邻域。在已有的七个有标注 test 图块上，用 benchmark.py 逐一对照保存的 TinyCD 预测。六块没有编辑。在 test_77 上去小前景修正 13 像素、改错 0；筛除修正 14、改错 10；填孔修正 1、改错 10。样例少且效果集中于单块，不据此启用默认后处理。若使用同目录命名的缓存图块，可运行 benchmark.py SAMPLES_DIR，逐块复查 mask 与 label。

单独用 CPU 重跑 test_77，原预测与模块七使用的 mask 逐像素一致；与历史批测缓存相差 1 像素，当次三种方法修正和改错的计数相同。翻转预测与原预测全图 IoU 约 0.835；13 像素图斑均值熵约 0.961 bit，翻转后该片内全部像素产生分歧。这些属于复核信号。标注只参与离线评估。

### 上游依据

[Rasterio / GDAL Sieve](https://rasterio.readthedocs.io/en/stable/api/rasterio.features.html#rasterio.features.sieve) · [scikit-image morphology](https://scikit-image.org/docs/stable/api/skimage.morphology.html) · [SciPy 距离变换](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.distance_transform_edt.html) · [SciPy entr](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.entr.html)
