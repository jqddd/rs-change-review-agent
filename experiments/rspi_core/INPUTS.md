# 本地输入与运行顺序

## 1. 选择运行方式

- 只需要理解或修改实验方法时，先看 [实验索引](README.md)，用合成输入运行 `test_core.py`。不需要任何工作台服务。
- 已有工作台导出的数字表时，用 `reproduce.py`。它按原图对做配对，统一复算五类与九类的统计，也可以加上 TinyCD、规划效率和复核预算。只需标准库的快速模式为 `--draws 0`，重抽区间需 NumPy。
- 要从影像重跑时，需要有权使用的输入、标注、检测器权重、MCP 服务和注册记录。按[工作台安装说明](../../integrations/rspi/README.md)在独立目录准备环境。原实验使用 Mac 上的 Python、Node、RSPi、NumPy、Pillow，部分脚本另需 pandas、rasterio、OpenCV、scikit-learn、PyTorch 和模型专用依赖。评测脚本不会替你生成受限数据。

## 2. 工作台与归档的对应关系

把本分支克隆到专用目录中的 `source`，从仓库根目录运行下列命令。第一条预览，第二条把文件写到同级目录。模板会把本机根路径填入扩展，已有不同内容的文件会触发停止。

```sh
python3 -I -B -S integrations/rspi/prepare_workspace.py
python3 -I -B -S integrations/rspi/prepare_workspace.py --install
```

下表中的路径从安装后的 `cross_scene/` 起算。实验输入由[公开数据说明](../../integrations/rspi/workspace/cross_scene/DATA.md)和[登记方案](../../integrations/rspi/workspace/cross_scene/active_comparison/PLAN.md)定义，标签仅在核验阶段使用。

| 环节 | 脚本与先决条件 |
| --- | --- |
| 样本与目标 | `confirm_data.py`、`confirm_questions.py`、`confirm_seal.py`、`confirm_lock.py`。从首轮的同类同尺寸样本计算历史成绩。用 `active_comparison/frames.py` 核对跨轮图像及旋转、镜像重复。 |
| 工作台调度 | 五类按 `dsfresh`、`dsbase`、`nextcontrol` 对齐。九类按 `dsmix`、`joinedrule` 和原有分组规则 `control` 加 `sensorcheck` 对齐。原组与增强组同时改变任务说明、历史信息，不能从该组差值单独估计其中一个因素。 |
| 本机进程与内存 | `memory_control/registration.py` 记录服务和代码摘要，`bounded.py` 控制单批执行与进程树用量。没有旧版配置历史的新目录可在服务清单生成后登记 `--new-workspace`，已有历史的目录保留原检查。仅 Mac 启用系统内存监测。 |
| 调度记录与评分 | 本机批次关闭后，`active_comparison/recount.py --plan` 核对同序输入。分别用 `recount.py fresh`、`recount.py mixed` 核实工具、掩膜与目标，随后用同样的组名运行 `summarize.py`。`audit_end.py` 和 `resources.py` 核对调用与资源。`prepare.py`、`publish.py` 仅组装本地工作台报告。 |
| 历史成绩 | `active_comparison/check_history_masks.py` 直接读取两种模型的掩膜和对应标注生成 `experience_input.csv`。`experience.py` 核对历史样本与验证样本相互独立。`exact_history.py` 和 `verify_history.py` 属于扩展敏感性分析。 |
| 规划调用 | `reuse/register.py --lock` 固定配置，`--source` 验证存档的首个答复。两个批次各用自己的键。完成后用 `active_comparison/reuse_detail.py fresh` 和 `mixed` 验证掩膜和其他栅格，`share_cost.py` 生成复算表。 |
| 复核排序 | `supplement/rank.py` 用开发批次估计工具与面积的历史先验，`supplement/review.py` 在排序结束后读标注打分。新增样本处理见下文。 |

扩展命令包括 `/rs-bounded`、`/rs-phrasing`、`/rs-reuse`、`/rs-study`。它们依赖本机已登记的项目、批次及各自的输入。措辞检查需要自行准备 `wording/questions.tsv`，每行依次存放题目键、技术说法、口语和带背景的需求。工作台核验会检查 24 行与原题键的对应关系。复用实验仍会重新执行本地模型推理。此前的云端会话已结束，不能复用旧授权。新在线请求需要单独配置和费用许可，本分支的安装、离线复算及交付回放都不要求联网。

## 3. 复算所需字段

CSV 使用带表头的 UTF-8 文件。布尔状态用 `True`、`False`，标记表内的开关用整数 0、1。以下为最小字段说明，原导出表可直接传入，无须删除多余列。数据文件、批次摘要、匿名键之间的关联都留在本地。

- `counts.csv` 每行对应一次图对与方法的组合。需要 `id,domain,parent,method,tp,fp,fn,tn`。四个计数须覆盖同一网格。所有固定组合包括 `fixed_01` 至 `fixed_12`，另有 `table_bifa,table_cf,strict_vote,tie_vote`、实际运行组和 `contract_bifa,contract_cf`。同尺寸下重复使用的固定模型预测必须一致。缺图不填零掩膜。
- `requests.csv` 需要 `mixed_index,arm,part,id,question,task,domain,selected,eligible,correct_task,correct_goal,has_product,correct_delivery,automatic,binary_available,status,mcps,model_calls,planner_calls`。只在本地对齐三个组的目标、问法和混排位置。未交付的请求仍保留在交付率分母内。
- `experience_input.csv` 的 `group` 为 `history` 或 `fresh`，`number` 为组内顺序，`bifa_` 和 `cf_` 各接 `tp,fp,fn,tn`。旧批次首 12 对用于选模，其余仅用于检查排序敏感性。新图必须逐项对应五类实验里 256 像素的综合地物控制组。
- `cost_numbers` 中每行记录顺序、初次出现的位置、原请求数、是否复用、历史选择和延期，以及两次实际交付的任务、工具、状态和掩膜一致性。具体列名和校验见 [recount_cost.py](../../integrations/rspi/workspace/cross_scene/active_comparison/cost_numbers/recount_cost.py)。
- 复核的 `approved_known.csv` 与 `approved_blind.csv` 需要 `id,split,domain,area,minimum,level,hold,mark`。使用冻结的第 4 档，所有 `hold` 必须为零。`signals_*.csv` 需要 `id,split,domain,parent,area,tp,fp,fn,truth_count`。原批次按旧归档的键序稳定处理平局，新增批次保持原登记顺序。

## 4. 第 6 页复核实验

[原始脚本](review/archive/)按原目录组织，保留对当时输入和规则摘要的核验。完整历史链路使用本地登记文件，含 `PLAN.md`、`train.idx.json`、`*.pins`、`freeze*.json`、批次和服务回执。原始记录以外的复算优先用 [priority.py](priority.py) 和上述数字表。不要关闭摘要检查来补齐缺失的实验记录。

| 步骤 | 原始代码 |
| --- | --- |
| 准备新增森林与道路样本 | `acquire.py`、`catalog.py`、`extra.py`。独立获取公开数据的步骤会访问对应数据源。按母图划分和查重。 |
| 生成模型输出和额外证据 | `infer.py`、`infer_road.py`、`signals.py`。森林额外证据模型的训练与特征代码在 `prep_arrays.py`、`pack.py`、`support.py`、`fit_support.py`。重训不保证与归档权重逐字节相同。 |
| 标记疑点与核对 | `replay_signal.py`、`adjudicate.py` 和 [实际使用的规则](review/runtime/mcp_services/cross_scene/alert_rules.py)。原有特征提取和对比排序还保留在 `collect.py`、`train_rank.py`、`assess_rank.py`。 |
| 复核预算和不确定性 | `ranked_approval.py`、`legacy_controls.py`、`priority_cost.py`。按来源分层，重抽单位为母图，保留同一母图下的全部窗口。复核优先级只使用标记和面积占比。 |

使用原脚本前，将其放在单独的本地实验目录，输出写到该目录。环境变量 `D`、`A`、`FF` 分别表示跨场景工作区、汇总目录和复核实验目录。`R` 是研究目录，`S` 是工作台根目录，`SRC` 是交付版源码，`WNET` 是带额外证据模块的隔离副本，`VFY` 是本地核验记录目录。部分历史脚本依赖当时的路径布局和输入版本。

要检查复核服务如何接入，可从包含交付提交的本地仓库生成独立副本。下列命令只在全新目录展开源码并应用 [服务接入补丁](review/server_hooks.patch)。不会改写原仓库，也不包含后续版本的森林复核功能。

```sh
python3 -I -B -S experiments/rspi_core/review/prepare_snapshot.py \
  --delivery "$DELIVERY" --dest "$NEW_REVIEW_COPY"
```

服务默认不开启额外计算。复现实验的逐图证据需要 CPU 检测器、单独提供的 `forest_support_v1.npz` 和原服务内的 `RS_ALERT_EVIDENCE=1`。权重由 [forest_support.py](review/runtime/mcp_services/cross_scene/forest_support.py) 核对长度与 SHA-256。数字表复算无需该权重。

## 5. 第 7 页交付验收

另备检出 d9ab8ef 的干净交付目录，使用该版本的环境和依赖。设置 `CC` 指向原跨场景归档、`VFY` 指向新建的本地核验目录、`MAC` 指向已部署的服务根目录。原始回放须能读取存档引用的本地图像路径。

```sh
# 在实验分支根目录设置验收脚本位置
CHECKS="$PWD/experiments/rspi_core/delivery"
cd "$DELIVERY"
PYTHONPATH="$PWD:$PWD/lagent-main${PYTHONPATH:+:$PYTHONPATH}" python3 -B "$CHECKS/replay.py"
PYTHONPATH="$PWD:$PWD/lagent-main${PYTHONPATH:+:$PYTHONPATH}" python3 -B "$CHECKS/real.py"
```

`replay.py` 重新验证提示内容与存档回复，再比较决策、状态和交付记录。`real.py` 明确指定任务，串行启动本机检测，比较存档掩膜。可在命令末尾指定单项 `T03s`、`T03l`、`T02`、`T04`、`T05` 或 `T06`。只有后一项脚本需要启动真实检测服务。
