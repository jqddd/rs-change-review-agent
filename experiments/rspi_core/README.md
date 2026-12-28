# 场景 C · 核心实验代码

本目录对应《遥感变化监测智能体核心实验报告》7 页。实验分支基于 [工作台 f752253](https://github.com/jqddd/rs-change-review-agent/tree/f752253b019659c7b6e7ae2d51b53ee9cacbdd08)。第 7 页的交付版核验使用 [d9ab8ef](https://github.com/jqddd/rs-change-review-agent/tree/d9ab8ef91db4103211f670337ad97b81b1ffb1c7)。这里保留实验入口，两批对照都不执行独立 M3 检查，输入影像须已对齐。

[工作台实验脚本](../../integrations/rspi/workspace/cross_scene/)按原布局存放，随 [工作台安装器](../../integrations/rspi/prepare_workspace.py) 校验并展开。[复算入口](reproduce.py) 可直接从外部目录读数。[复核实验](review/)与[交付验收](delivery/)单独存放。分支未改动日常路由、检测器、权重或模型阈值。

## 按报告查代码

| 页码 | 研究问题 | 对应源码和口径 |
| --- | --- | --- |
| 1–2 | 五类任务打乱后，按需求选模能否超过固定组合 | [新图问法](../../integrations/rspi/workspace/cross_scene/confirm_questions.py)、[组批](../../integrations/rspi/workspace/cross_scene/confirm_lock.py)、[工作台推理](../../mcp_services/cross_scene/followup.py)、[配对计数](../../integrations/rspi/workspace/cross_scene/active_comparison/recount.py)、[评分和区间](../../integrations/rspi/workspace/cross_scene/confirm_math.py)。在每种尺寸上固定一个模型，4 × 3 共 12 组。另有 [TinyCD 建筑模型](../../mcp_services/cross_scene/fixed_building.py) 和查表、投票对照。 |
| 3 | 九类混排与五类新图能否按目标交付 | [同序对照](../../integrations/rspi/workspace/cross_scene/paired_lock.py)、[模型提示版本](../../integrations/rspi/workspace/cross_scene/ds_lock.py)、[任务判定](../../mcp_services/cross_scene/deepseek_panel.py)、[交付统计](../../integrations/rspi/workspace/cross_scene/active_comparison/summarize.py)。[18 类措辞检查](../../integrations/rspi/workspace/cross_scene/wording/)只测功能。 |
| 4 | 历史 12 对能否预测新图 100 对上的模型顺序 | [历史分数生成](../../integrations/rspi/workspace/cross_scene/confirm_seal.py)、[两候选掩膜核验](../../integrations/rspi/workspace/cross_scene/active_comparison/check_history_masks.py)、[历史取样](../../integrations/rspi/workspace/cross_scene/active_comparison/experience.py)、[独立复算](../../integrations/rspi/workspace/cross_scene/active_comparison/verify_history.py)。只用旧批次前 12 对符合条件的图选模，100 对新图在五类批次中已计数。 |
| 5 | 像素误报与空图告警有何区别 | [risk 和案例计数](reproduce.py)、[原始像素统计](../../integrations/rspi/workspace/cross_scene/confirm_eval.py)。标注没有目标且预测至少一个变化像素即算一次空图告警。单图示例按请求序号 603、515、549 核对，未用于选模。 |
| 6 | 同样的人工名额能查出多少空图误报 | [工具和面积先验](../../integrations/rspi/workspace/cross_scene/supplement/rank.py)、[疑点规则](review/runtime/mcp_services/cross_scene/alert_rules.py)、[稳定排序](review/runtime/agent_framework/alert_inbox.py)、[原始评估](review/archive/ranked_approval.py)、[旧基线外推](review/archive/legacy_controls.py)、[独立复算](priority.py)。只调整复核顺序，保留原告警和掩膜。 |
| 7 | 重复需求能否复用规划，交付版是否一致 | [首答登记](../../integrations/rspi/workspace/cross_scene/reuse/register.py)、[复用和历史选择](../../integrations/rspi/workspace/cross_scene/reuse/adapter.py)、[逐图重新推理](../../integrations/rspi/workspace/cross_scene/reuse/worker.py)、[栅格核对](../../integrations/rspi/workspace/cross_scene/active_comparison/reuse_detail.py)、[请求数复算](../../integrations/rspi/workspace/cross_scene/active_comparison/cost_numbers/recount_cost.py)、[交付回放](delivery/replay.py)、[六条真实推理](delivery/real.py)。 |

## 不带实验数据时先做检查

从仓库根目录执行。只需 Python 3.11 或以上的标准库，无需安装模型、启动工作台或提供 API 密钥。

```sh
python3 -I -B -S integrations/rspi/prepare_workspace.py --smoke
python3 -I -B -S experiments/rspi_core/test_core.py
python3 -I -B -S experiments/rspi_core/reproduce.py --help
```

第一条验证模板摘要与基础计算。第二条用合成输入检查来源等权、像素合并、交付分类、空图告警、复核保序、历史分组和首答复用。通过这些检查只表明代码能按约定计算。

## 持有已获授权的本地记录时复算

运行下例前，将环境变量指向自己的归档目录。归档放在仓库以外。`reproduce.py` 只读 CSV 和核验清单，向标准输出打印汇总 JSON，不访问网络、不调用模型、不写回原目录。不要使用 Python 的优化模式关闭原实验的断言。

```sh
# A 指向 active_comparison。先做不含区间的快速核算
python3 -I -B -S experiments/rspi_core/reproduce.py --comparison "$A" --draws 0

# 完整复算需要 NumPy。D 是 cross_scene 的归档根目录，FF 是复核实验归档
python3 -B experiments/rspi_core/reproduce.py \
  --comparison "$A" --tiny "$D/specialist" \
  --cost "$A/cost_numbers" --review "$FF" --draws 5000
```

| 参数 | 需要的输入 |
| --- | --- |
| `--comparison` | `fresh/`、`mixed/` 各自的 `counts.csv` 和 `requests.csv`，以及根目录的 `experience_input.csv`。存在 `evidence.json` 时核对文件摘要。 |
| `--tiny` | 可选。原 `specialist/` 下的 `counts.csv` 和 `evidence.json`。 |
| `--cost` | 可选。首答复用核验导出的 `fresh.csv`、`mixed.csv`。估计的是规划请求数，不涉及实际账单或用时。 |
| `--review` | 可选。`approved_known.csv`、`approved_blind.csv` 和 `signals_unseen.csv`、`signals_medium_test.csv`、`signals_road_test.csv`。如存在同名的标记清单 JSON 则校验摘要。 |

[字段说明与执行顺序](INPUTS.md)说明各文件如何产生。缺少必要文件、请求错配、标注计数不一致或校验失败时请核对归档。不要用空表代替缺失批次。仓库中没有影像、标注、权重、模型答复、运行会话、逐图结果或凭据的新增副本。仅克隆代码无法还原原批次分数。

## 解释范围

- 五类 966 对新图与九类 1,087 条混排分别计分。九类中的 593 对光学图属于开发回测，另外 494 条用于不同任务的交付核查。两批各自的 `original` 含义见[实验方案](../../integrations/rspi/workspace/cross_scene/active_comparison/PLAN.md)。
- 先按每个来源汇总像素，再在同一任务内对来源等权，最后对五类任务等权。区间按来源分层、成对重抽母图，每次重新选择最佳固定组合。共同出图的 F1 必须同时报告样本数。
- 复核使用原批次和另外的森林、道路样本，主预算为前 96 条。标记先冻结，预算比较属于事后分析。查到更多空图误报不等于系统自动消除了它们。
- 交付验证分为归档回放与指定任务后的实际推理。两者都不能证明交付版已重新完成全量自然语言在线实验。
