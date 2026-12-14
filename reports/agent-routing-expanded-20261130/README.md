# 五工具扩展选路验收：2026-11-30

本次承接已完成的两工具、四任务三轮验证，扩展到同一目录中的五个候选工具、十二个用例。真实调用 DeepSeek，读取本应用保存在当前 Windows 用户凭据管理器的 Key；报告中不保存密钥。

## 执行与结果

整轮命令：

```cmd
D:\AIProjects\Change-Agent\agent_runtime\.venv\Scripts\python.exe D:\AIProjects\Change-Agent\scripts\evaluate_agent_routing.py --suite expanded
```

- 整轮目录：`outputs/mcp-agent-routing/20261130-232731-8fc200ba`。
- 自动执行检查和严格检查均为12/12通过，无参数/工具名错误。
- 7次真实推理：建筑、道路、混合地物、森林、语义变化，以及建筑/道路的改写问法。
- 5个不调用用例：SAR输入缺失、T2缺失、语义原生尺寸不匹配、无树种识别能力、双期尺寸/网格不匹配。
- 检查实际调用使用题目提供的路径；语义用例额外检查前后地类图与转换图。读取全部7个实际二值Mask核对前景像素数，与工具记录一致。
- 框架行为及评分逻辑共30项自动化测试通过。

预期工具标签仅留在评分端，不进入模型提示；不同用例使用独立历史。模型依据任务描述、已声明的输入元数据和工具说明选路，本测试不证明模型能从原始图像自行识别模态/质量。

## 人工检查发现与修正

整轮动作检查虽全通过，但 `semantic_wrong_size` 的回答末尾曾建议授权缩放后再调用。该建议不应绕过原生尺寸契约。系统说明已补充：用户同意不能扩大工具能力或放宽输入契约；没有合规数据/支持的前置工具时应明确说明缺项。同时明确像素统计与地类转换像素计数无需地理参考，面积/地理坐标换算才需要相应空间信息。

修正后仅复测受影响用例：

```cmd
D:\AIProjects\Change-Agent\agent_runtime\.venv\Scripts\python.exe D:\AIProjects\Change-Agent\scripts\evaluate_agent_routing.py --suite expanded --case semantic_wrong_size
```

目录为 `outputs/mcp-agent-routing/20261130-233220-26c25864`，1/1通过。人工核对回答正确保持停止，没有再建议通过授权缩放绕过输入契约。整轮12项是修正前记录，修正后没有重复推理所有模型；30项自动化测试在修正后通过。自动调用检查不等于自然语言全部事实均已自动验证。

## 数据与结论范围

- 建筑/道路及改写任务复用现有 `Multi_change/demo_images/A.png`、`B.png`。
- 混合地物使用T03官方DSIFN发布演示样例，不属于独立留出集。
- 森林使用T05已有Forest-Change样例，数据准备包含发布者风格的离线缩放。
- 语义变化使用T04原生512合成样例，仅验证执行和输出结构。
- 对齐均为样例作者假设，本次未检查/校正配准，未评价场景精度、泛化能力、模型择优或固定流程收益。

可确认：在本小样本测试集，Agent能在五种任务工具中正确选路，并遵守测试中的部分输入和能力边界。不能外推为全部18服务或完整自适应复核闭环已验收。

`baseline_summary.json` 和 `boundary_recheck_summary.json` 为原始汇总副本；`inference_evidence.json` 记录实际产物、像素统计和哈希。原图、权重和推理输出仍留在本机。
