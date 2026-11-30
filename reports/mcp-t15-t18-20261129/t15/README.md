# T15 CVA＋Otsu 验证（2026-11-29）

主路线是独立NumPy高光谱变化向量L2公式及Otsu/固定实验阈值，CPU，不需要模型权重。MCP工具 `rs_cva_detect_hyperspectral_changes`，资源 `rs://capabilities/hyperspectral_cva`。

- `tests.log`：33项专用数值/输入/输出检查通过，涵盖L2及有符号分量、Otsu两峰、常数/弱差异/统一强差异退化行为、固定阈值、坏波段交集和坏波段NoData、波长/FWHM/单位/scaleoffset、微米数值误填nm拒绝、质量掩膜、日期、网格、输出唯一与输入不变。
- `reference_equivalence.json`：12组固定随机光谱数组，独立CVA幅度及Otsu阈值与changedet固定提交参考公式最大差均0。仅比较基础公式，不冒充其完整部署流程或高光谱官方基准。
- `native_smoke.json`：两次实际CVA调用，不使用替代预测器；两个运行目录不同，Mask一致，输入文件hash不变，GeoTIFF坐标与NoData一致。
- `summary.json`：首版摘要。公共MCP调用证据由父任务统一验收保存。

合成48×64、16个波段中保留13个，B003/B010/B012分别因两期good-band交集或显式排除而剔除；默认策略170候选、36无效像素。这些数值是构造输入的计算检查，**不是真实高光谱精度或泛化结果**。

输入需同区已配准的可比地表反射率、声明匹配的波长/带宽与谐调身份、显式坏波段及空间QA。输出类无关变化候选和差异，不输出语义/原因或校准概率。默认0.06 floor未校准；HyperSIGMA任务微调备用未实现。

完整输入与限制见 `algorithms/hyperspectral_cva/README.md`。
