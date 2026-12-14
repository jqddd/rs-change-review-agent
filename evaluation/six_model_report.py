"""Append MCI to five frozen deployments without changing earlier evidence."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import html
import itertools
from pathlib import Path
import shutil
import zipfile

import numpy as np

from . import analyze
from . import five_model_report as frozen_five
from .core import ROOT, aggregate, digest_json, read_json, score_prediction, sha256_file, summarize, write_json

MODELS = ("ddpm_cd", "changeformer", "bit", "tinycd", "snunet", "mci")
LABELS = dict(frozen_five.LABELS, mci="MCI")
TRANSFORMS = frozen_five.TRANSFORMS
OLD_BASE = frozen_five.OLD_BASE
SNUNET_BASE = frozen_five.NEW_BASE
NEW_BASE = ROOT / "work/mci-unified-eval-20261123"
DEFAULT_OUTPUT = ROOT / "reports/six-model-suitability-20261123"
FROZEN_PROTOCOL_SHA256 = frozen_five.FROZEN_PROTOCOL_SHA256
MCI_WEIGHT_SHA256 = "34c6926342c40fdd6d50b43d50257cb46cb6b61763448de9ee551828a64b3eb9"
MCI_PROFILE = "mci_original_full_resident"
CORRECTIONS = ("mci_corrects_base_fn_pixels", "mci_adds_fp_pixels", "base_corrects_mci_fn_pixels", "base_adds_fp_pixels")
verify_semantics = frozen_five.verify_semantics
verify_suite_identity = frozen_five.verify_suite_identity


def load_inputs(base, snunet_base, mci_base):
    protocol, manifests = frozen_five.load_inputs(base, snunet_base)
    for name in ("protocol.json", "manifest.json", "stress_manifest.json"):
        if sha256_file(base / "prepared" / name) != sha256_file(mci_base / "prepared" / name):
            raise ValueError("MCI prepared inputs differ from frozen evidence: " + name)
    return protocol, manifests


def verified_suite(base, suite, model, protocol, infos, labels):
    record, rows, masks = frozen_five.verified_suite(base, suite, model, protocol, infos, labels)
    if model == "mci" and (
            record["identity"].get("deployment", {}).get("profile") != MCI_PROFILE
            or [w["sha256"] for w in record["identity"].get("weights", [])] != [MCI_WEIGHT_SHA256]):
        raise ValueError("Report requires the fixed original MCI checkpoint/full-resident profile")
    return record, rows, masks


def verify_cost(cost, record, protocol):
    observed = frozen_five.verify_cost(cost, record, protocol)
    if record["identity"]["model"] == "mci" and cost.get("profile") != MCI_PROFILE:
        raise ValueError("Cost audit MCI profile differs")
    return observed


def verify_caption_cost(cost, record, protocol, primary_audit_sha256=None):
    """Validate the separate full-tool caption cost; never alter detect rankings."""
    identity = record["identity"]
    if (identity["model"] != "mci" or cost["model"] != "mci" or cost["profile"] != MCI_PROFILE
            or cost["protocol_sha256"] != digest_json(protocol)
            or cost["accuracy_identity_sha256"] != digest_json(identity)
            or cost["pairs"] != 60 or cost["primary_detect_all_masks_equal_full_pass"] is not True):
        raise ValueError("MCI caption cost identity/count/prediction mismatch")
    for field, identity_field in (("environment", "environment"), ("source_sha256", "model_source_sha256"), ("weights", "weights")):
        if digest_json(cost[field]) != digest_json(identity[identity_field]):
            raise ValueError("MCI caption cost differs from accuracy: " + field)
    if cost["accuracy_predictions_sha256"] != record["predictions_sha256"]:
        raise ValueError("MCI caption cost accuracy mask archive differs")
    if primary_audit_sha256 is not None and cost["main_detection_audit_sha256"] != primary_audit_sha256:
        raise ValueError("MCI caption cost main detection audit differs")
    rows = cost["rows"]
    expected = protocol["suites"]["stress"]["clean_reference_names"]
    if ([row["name"] for row in rows] != expected
            or any(row["matches_full_pass"] is not True or not isinstance(row["caption"], str) for row in rows)):
        raise ValueError("MCI caption cost clean60 order/text/prediction mismatch")
    values = {}
    for key in ("detect", "caption", "sequential_total"):
        times = 1000*np.asarray([row[key + "_seconds"] for row in rows], np.float64)
        if not np.isfinite(times).all() or np.any(times < 0):
            raise ValueError("Invalid MCI caption audit timing: " + key)
        observed = dict(mean_ms=float(times.mean()), median_ms=float(np.median(times)),
                        p95_ms=float(np.percentile(times, 95)), max_ms=float(times.max()))
        if any(not np.isclose(cost["summary"][key][field], value, rtol=1e-10, atol=1e-8)
               for field, value in observed.items()):
            raise ValueError("MCI caption audit summary differs: " + key)
        values[key] = times
    if np.any(values["sequential_total"] + 1e-6 < values["detect"] + values["caption"]):
        raise ValueError("MCI sequential total cannot be shorter than its two calls")
    for field in ("peak_allocated_mib", "peak_reserved_mib", "load_seconds"):
        if not np.isfinite(cost[field]) or cost[field] < 0:
            raise ValueError("Invalid MCI caption audit resource value: " + field)
    begin, end = [datetime.fromisoformat(cost[k].replace("Z", "+00:00")) for k in ("started_utc", "finished_utc")]
    if begin.utcoffset() is None or end.utcoffset() is None or begin > end:
        raise ValueError("Invalid MCI caption audit interval")
    return cost["summary"]


def verify_cost_window(costs):
    """Reject cross-day, distant or overlapping runs masquerading as a fresh audit."""
    if set(costs) != set(MODELS):
        raise ValueError("Exactly six fresh cost audits are required")
    intervals = []
    audit_ids = {cost.get("audit_id") for cost in costs.values()}
    if len(audit_ids) != 1 or any(not isinstance(i, str) or not i for i in audit_ids):
        raise ValueError("Cost audits require one nonempty common audit_id")
    for model in MODELS:
        cost = costs[model]
        begin, end = [datetime.fromisoformat(cost[k].replace("Z", "+00:00"))
                      for k in ("started_utc", "finished_utc")]
        if begin.utcoffset() is None or end.utcoffset() is None or begin > end:
            raise ValueError("Invalid UTC audit interval: " + model)
        intervals.append((begin, end, model))
    intervals.sort()
    local = timezone(timedelta(hours=8))
    dates = {t.astimezone(local).date() for begin, end, _ in intervals for t in (begin, end)}
    if len(dates) != 1 or intervals[-1][1] - intervals[0][0] > timedelta(hours=12):
        raise ValueError("Six costs must be measured in one local day / 12-hour window")
    if any(end > next_begin for (_, end, _), (next_begin, _, _) in zip(intervals, intervals[1:])):
        raise ValueError("Cost audits overlap; serialized model processes are required")
    environments = {digest_json(cost["environment"]) for cost in costs.values()}
    if len(environments) != 1:
        raise ValueError("Six cost audits must share an identical environment")
    return dict(started_utc=intervals[0][0].isoformat(), finished_utc=intervals[-1][1].isoformat(),
                local_date=str(next(iter(dates))), timezone="Asia/Shanghai", audit_id=next(iter(audit_ids)),
                models_in_measured_order=[r[2] for r in intervals], pairs_per_model=60,
                interpretation="Fresh same-window serialized matched60 measurements; no latency filtering.")


def mci_detail(base_model, base_masks, mci_masks, gt, rows_base, rows_mci, infos, pair, costs):
    """Explain both directions; never report rescued FN without the added FP."""
    per_image, union_rows, intersection_rows = [], [], []
    for a, b, truth, row, other, info in zip(base_masks, mci_masks, gt, rows_base, rows_mci, infos):
        rescued = int(np.count_nonzero(truth & ~a & b))
        added = int(np.count_nonzero(~truth & ~a & b))
        lost = int(np.count_nonzero(truth & a & ~b))
        removed = int(np.count_nonzero(~truth & a & ~b))
        per_image.append(dict(base_model=base_model, candidate_model="mci", name=info["name"],
                              group=info["group"], building_size_group=info["building_size_group"],
                              mci_corrects_base_fn_pixels=rescued, mci_adds_fp_pixels=added,
                              base_corrects_mci_fn_pixels=lost, base_adds_fp_pixels=removed,
                              base_iou=row["iou"], mci_iou=other["iou"],
                              base_fp=row["fp"], mci_fp=other["fp"]))
        union_rows.append(dict(tp=row["tp"] + rescued, fp=row["fp"] + added,
                               fn=row["fn"] - rescued, tn=row["tn"] - added))
        intersection_rows.append(dict(tp=row["tp"] - lost, fp=row["fp"] - removed,
                                      fn=row["fn"] + lost, tn=row["tn"] + removed))
    totals = {key: sum(r[key] for r in per_image) for key in CORRECTIONS}
    expected = dict(zip(CORRECTIONS, [pair[k] for k in (
        "b_corrects_a_fn_pixels", "b_adds_fp_pixels", "a_corrects_b_fn_pixels", "a_adds_fp_pixels")]))
    if totals != expected:
        raise ValueError("MCI detailed direction disagrees with pair diagnostic")
    def group_summary(indices):
        return dict(image_count=len(indices), **{k: sum(per_image[i][k] for i in indices) for k in CORRECTIONS},
                    base=aggregate([rows_base[i] for i in indices]),
                    mci=aggregate([rows_mci[i] for i in indices]),
                    fixed_union_diagnostic=aggregate([union_rows[i] for i in indices]),
                    fixed_intersection_diagnostic=aggregate([intersection_rows[i] for i in indices]))
    groups = {group: group_summary([i for i, r in enumerate(infos) if r["group"] == group])
              for group in ("building_positive", "no_annotated_change", "road_only")}
    areas = {area: group_summary([i for i, r in enumerate(infos) if r["building_size_group"] == area])
             for area in ("none", "small_le_1pct", "medium_le_5pct", "large_gt_5pct")}
    detail = dict(base_model=base_model, candidate_model="mci", scope="clean full 1929 pairs", **totals,
                  shared_fn_pixels=pair["shared_fn_pixels"], shared_fp_pixels=pair["shared_fp_pixels"],
                  fixed_union_diagnostic=pair["fixed_union_diagnostic"],
                  fixed_intersection_diagnostic=pair["fixed_intersection_diagnostic"],
                  positive_image_iou_wins=pair["positive_image_iou_wins"],
                  negative_image_fewer_fp_wins=pair["negative_image_fewer_fp_wins"],
                  by_group=groups, by_building_size=areas,
                  summed_audit_mean_ms=costs[base_model]["mean_ms"] + costs["mci"]["mean_ms"],
                  cost_interpretation="Sum of two measured single-model means; both models must run. No fused workflow or end-to-end policy was measured.",
                  top_fn_correction_cases=sorted(per_image, key=lambda r: (-r[CORRECTIONS[0]], r["name"]))[:10],
                  top_added_fp_cases=sorted(per_image, key=lambda r: (-r[CORRECTIONS[1]], r["name"]))[:10],
                  interpretation="GT-dependent offline diagnostics, with false-positive tradeoffs. No threshold, checkpoint, fusion or routing policy selected.")
    return detail, per_image


def render_charts(out, clean, stress, pairs, details):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 160})
    names = [LABELS[m] for m in MODELS]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    for ax, (title, ylabel, values) in zip(axes, [
            ("Full-set foreground IoU", "IoU (%)", [100 * r["iou"] for r in clean]),
            ("Fresh matched60 detect latency", "Mean ms / pair", [r["mean_ms"] for r in clean]),
            ("Full-set peak Torch allocation", "Allocated MiB", [r["peak_allocated_mib"] for r in clean])]):
        bars = ax.bar(names, values, color=["#315b78"] * 5 + ["#ae643c"])
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=25)
        ax.set_ylim(0, max(values) * 1.22)
        for bar, value in zip(bars, values):
            ax.annotate(f"{value:.2f}", (bar.get_x() + bar.get_width()/2, value),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    fig.suptitle("Six fixed deployments | accuracy/memory: 1,929 pairs | cost: same-window clean60 | batch1 FP32")
    fig.savefig(out / "clean_comparison.png")
    plt.close(fig)


    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    for ax, transform in zip(axes, TRANSFORMS):
        rows = {r["model"]: r for r in stress if r["transform"] == transform}
        ax.bar(names, [100 * rows[m]["clean_matched_iou"] for m in MODELS], width=.65,
               color="#ced8df", label="Same clean60")
        ax.bar(names, [100 * rows[m]["iou"] for m in MODELS], width=.35,
               color="#315b78", label=transform)
        ax.set_title(transform + " | B only", loc="left")
        ax.set_ylabel("Foreground building IoU (%)")
        ax.set_ylim(0, 100)
        ax.tick_params(axis="x", rotation=25)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Fixed observation stress | 60 same pairs per transform | 180 observations/model | descriptive subset")
    fig.savefig(out / "stress_comparison.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    x = np.arange(5)
    peer_names = [LABELS[d["base_model"]] for d in details]
    for ax, keys, title in [(axes[0], CORRECTIONS[:2], "Adding MCI to each base mask"),
                            (axes[1], CORRECTIONS[2:], "Adding each base to the MCI mask")]:
        ax.bar(x - .18, [d[keys[0]] for d in details], width=.36, color="#28785b", label="Corrected FN pixels")
        ax.bar(x + .18, [d[keys[1]] for d in details], width=.36, color="#b45f4c", label="Added FP pixels")
        ax.set_xticks(x, peer_names)
        ax.set_title(title, loc="left")
        ax.set_ylabel("Pixels across 1,929 clean pairs")
        ax.tick_params(axis="x", rotation=15)
        ax.legend(frameon=False, fontsize=8)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    fig.suptitle("MCI complementarity | both directions and FP cost | offline diagnostics only")
    fig.savefig(out / "mci_complementarity.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(15, 9), constrained_layout=True)
    names = [LABELS[p["a"]] + " + " + LABELS[p["b"]] for p in pairs]
    for ax, key, title in [(axes[0], "fixed_union_diagnostic", "Fixed union (OR)"),
                            (axes[1], "fixed_intersection_diagnostic", "Fixed intersection (AND)")]:
        values = [100 * p[key]["iou"] for p in pairs]
        ax.barh(names, values, color=["#ae643c" if p["b"] == "mci" else "#315b78" for p in pairs])
        ax.invert_yaxis()
        ax.set_title(title, loc="left")
        ax.set_xlabel("Global foreground IoU (%)")
        ax.set_xlim(0, 100)
        for i, value in enumerate(values):
            ax.text(value + .5, i, f"{value:.2f}", va="center", fontsize=8)
    fig.suptitle("All 15 model pairs | both models must run; summed cost | no fusion policy selected")
    fig.savefig(out / "pair_fusion_diagnostics.png")
    plt.close(fig)



def render_report(results, records):
    clean, stress, pairs = (results[k] for k in ("clean", "stress", "pair_diagnostics"))
    details = results["mci_complementarity"]
    fmt, table = analyze.fmt, analyze.table
    ranking = sorted(clean, key=lambda r: r["iou"], reverse=True)
    mci = next(r for r in clean if r["model"] == "mci")
    window = results["cost_audit_window"]
    sections = [
        "<h1>六模型建筑变化场景适用性评估</h1>",
        "<p>MCI、DDPM-CD、ChangeFormer、BIT、TinyCD、SNUNet-CD C16 · LEVIR-MCI 官方测试列表 1,929 对 · 固定压力 180 对/模型 · 2026-11-23</p>",
        "<p class='notice'>MCI 作为原始 Change-Agent 感知模型基线补入。旧五模型准确率与压力证据保持原样，六模型成本在本轮共同窗口串行重测。这些结果不代表独立域外泛化、各论文官方实验成绩或 Agent 调度收益。</p>",
        "<h2>本轮观察</h2>",
        f"<p>MCI 建筑前景 IoU 为 {fmt(100*mci['iou'], 4)}%，F1 为 {fmt(100*mci['f1'], 4)}%。本批 IoU 点估计最高为 {LABELS[ranking[0]['model']]}（{fmt(100*ranking[0]['iou'])}%）。固定数据、固定权重的点估计未经显著性检验，不能当作普遍排名。</p>",
        "<p>MCI 原始输出为三类：0背景、1道路变化、2建筑变化。本轮先对原三类 logits 做 argmax，再取类别2形成建筑二值 mask；道路预测和道路标注均按建筑任务负类处理。没有把类别1和2合并，也没有重算建筑对背景的二分类概率。</p>",
        "<p>MCI 保留 encoder、encoder_trans 和变化描述 decoder 常驻显存。六模型主表的 detect 保持原始前向路径（包括 encoder_trans 内的 caption-neck 计算），不调用 decoder.sample 文字生成、不写可视化文件。显存包含描述 decoder 的驻留开销；不等同于裁剪描述分支后的纯检测部署成本。变化描述工具额外耗时单列附录；本轮未评估三类 MIoU、Caption 质量指标或完整LLM交互时延。</p>",
        "<p>本轮评估当前仓库 MCI 部署与既有权重：encoder/decoder 严格匹配；encoder_trans 的当前源码所需参数无缺失，但权重中额外942个张量键按原 predict.py 的 strict=False 兼容行为忽略。完整键名与统计保存在配置和部署证据；不能据此声称检查点所有张量都参与推理或完整复现论文实现。</p>",
        "<h2>完整测试集：六模型</h2>",
        table(["模型", "对数", "IoU %", "F1 %", "Precision %", "Recall %", "clean60均时 ms", "P95 ms", "全量 allocated MiB", "全量 reserved MiB"],
              [[LABELS[r['model']], r['image_count']] + [fmt(100*r[k]) for k in ('iou', 'f1', 'precision', 'recall')]
               + [fmt(r[k]) for k in ('mean_ms', 'p95_ms', 'peak_allocated_mib', 'peak_reserved_mib')] for r in clean]),
        "<img src='clean_comparison.png' alt='六模型完整集精度、共同短测成本和全量显存'>",
        "<p>先累计全量像素 TP/FP/FN/TN，再计算建筑前景 IoU/F1，非 MIoU 或逐图平均 IoU。GT 第一通道255为建筑正类，128道路和0背景为负类。RGB 原生256×256、batch1 FP32、关闭TF32、2 CPU线程、三次预热，无TTA、后处理、阈值搜索或测试标签调参。各模型保留与权重匹配的原生归一化。</p>",
        "<p>MCI 使用原 predict.py 的逐通道 float32 归一化：均值[0.39073,0.38623,0.32989]×255，标准差[0.15329,0.14628,0.13648]×255。部署与权重身份见<a href='mci_deployment.json'>MCI补充协议</a>；SNUNet 仍使用 LEVIR C16 配置，见<a href='snunet_deployment.json'>SNUNet补充协议</a>。</p>",
        "<h2>共同窗口 matched60 成本复测</h2>",
        f"<p>六模型使用相同60对原图及原始顺序，各独立进程串行测量一轮，不筛除慢样本。窗口 UTC {html.escape(window['started_utc'])} 至 {html.escape(window['finished_utc'])}，上海日期 {html.escape(window['local_date'])}。每次预测均与该模型完整集结果逐像素一致。</p>",
        "<p>matched60 是三个 GT 组各20对的固定分层短测，其成本分布不等于完整1929对工作负载的成本分布。均时包含适配器读图、校验、预处理、GPU推理及CPU mask返回，前后同步CUDA；排除模型加载、预热、标签、指标、落盘及LLM。它不是纯网络速度排名。</p>",
        table(["模型", "对数", "中位 ms", "最长 ms", "短测 allocated MiB", "短测 reserved MiB", "加载 s"],
              [[LABELS[r['model']], r['cost_pairs']] + [fmt(r[k]) for k in ('median_ms', 'cost_max_ms', 'cost_peak_allocated_mib', 'cost_peak_reserved_mib', 'cost_load_seconds')] for r in clean]),
        "<p>显存是 PyTorch peak allocated/reserved，含模型驻留，不是 nvidia-smi 整机占用。主图显存来自各模型全量测试，本轮共同短测显存在上表；未测 CPU-only 性能或整机CPU/RAM。MCI 含未被检测路径调用的描述 decoder 驻留。</p>",
        table(["模型", "全量均时 ms", "全量中位 ms", "全量P95 ms", "全量最长 ms"],
              [[LABELS[r['model']]] + [fmt(r[k]) for k in ('full_pass_mean_ms', 'full_pass_median_ms', 'full_pass_p95_ms', 'full_pass_max_ms')] for r in clean]),
        "<p>全量时长保留原始中断与异常等待，速度主比较使用本轮共同60对。旧DDPM全量运行存在单次2661.44秒等待离群点，原记录保留，没有将其删除或归因于网络。</p>",
        "<h2>建筑负样本误报</h2>",
        table(["模型", "任意FP图 / 1051", "负类FP像素率 %", "无标注变化FP图 / 953", "仅道路FP图 / 98"],
              [[LABELS[r['model']], f"{r['no_building_any_fp_images']} / {r['no_building_images']}", fmt(100*r['no_building_fp_pixel_rate']),
                records[r['model']]['summary']['groups']['no_annotated_change']['negative_diagnostics']['images_with_any_prediction'],
                records[r['model']]['summary']['groups']['road_only']['negative_diagnostics']['images_with_any_prediction']] for r in clean]),
        "<p>878对含建筑变化、953对无标注变化、98对仅道路变化。“任意FP图”仅要求1个建筑预测正像素，不是业务报警阈值；负样本表示没有标注建筑变化，实际可能存在未标注变化。</p>",
        "<h2>固定受控扰动：180对/模型</h2>",
        "<p>官方列表三个GT组各前20对，共60对。仅改变B：右4/下4像素错位并复制边缘、PIL GaussianBlur radius1.5、固定种子RGB高斯噪声σ10。A与原场景GT保持不变，每个变换对照相同clean60。它是描述性压力子集，不能外推总体鲁棒性或据此调参。</p>",
        table(["模型", "扰动", "对数", "同60原图IoU %", "受扰IoU %", "差值 pp", "受扰F1 %"],
              [[LABELS[r['model']], r['transform'], r['image_count'], fmt(100*r['clean_matched_iou']), fmt(100*r['iou']), fmt(r['iou_delta_pp']), fmt(100*r['f1'])] for r in stress]),
        "<img src='stress_comparison.png' alt='六模型固定扰动与相同原图对照'>",
        "<h2>MCI 与其余五模型的双向互补</h2>",
        "<p>每行把其他检测器作为基线、MCI作为候选，同时列出补回漏检与新增误报，并列出反方向。数字是完整1929对的像素计数，不是正确识别的建筑物个数。GT组、建筑面积档位和前10案例见JSON；逐图证据见CSV。</p>",
        table(["基线", "MCI补基线FN", "MCI新增FP", "基线补MCI FN", "基线新增FP", "共享FN", "共享FP", "双模型均时和 ms"],
              [[LABELS[d['base_model']]] + [d[k] for k in CORRECTIONS] + [d['shared_fn_pixels'], d['shared_fp_pixels'], fmt(d['summed_audit_mean_ms'])] for d in details]),
        "<img src='mci_complementarity.png' alt='MCI与其他五模型的双向补漏和新增误报'>",
        "<h2>全部十五对 OR / AND 离线诊断</h2>",
        table(["A", "B", "B补A漏检", "B新增FP", "A补B漏检", "A新增FP", "OR IoU %", "AND IoU %"],
              [[LABELS[p['a']], LABELS[p['b']]] + [p[k] for k in ('b_corrects_a_fn_pixels', 'b_adds_fp_pixels', 'a_corrects_b_fn_pixels', 'a_adds_fp_pixels')]
               + [fmt(100*p[k]['iou']) for k in ('fixed_union_diagnostic', 'fixed_intersection_diagnostic')] for p in pairs]),
        "<img src='pair_fusion_diagnostics.png' alt='全部十五对固定并集和交集诊断'>",
        "<p>OR/AND 是事后固定组合，两个模型都必须运行。双模型均时和仅是两次单模型实测均值相加，不是已经测量的融合工作流时延。依赖GT的逐图择优oracle只描述互补空间，不是全局micro-IoU最优上界，也不是可部署的Agent收益。</p>",
        "<h2>验证、限制与下一步</h2>",
        "<p>两套结果逐模型检查COMPLETE、协议、identity、CSV/NPZ SHA256、名字/顺序和二值mask；从mask与已核验GT逐图重算混淆矩阵、道路/背景误报、分组与汇总。clean/stress身份仅允许suite不同；成本需绑定该模型准确率身份、相同环境、共同audit_id和不重叠时段。</p>",
        "<ul>" + ''.join('<li>' + html.escape(limit) + '</li>' for limit in results['limitations']) + "</ul>",
        "<p>MCI权重来自LEVIR-MCI；其他权重多来自LEVIR-CD，这两套数据来源相关。训练/地理重叠尚未排除，本批测试多次被查看，不是盲测或域外泛化证据。新增检测器能否在MCI失效时有效复核，仍需独立开发集冻结可观测触发条件，再在保留集对比固定流程、规则调度和Agent，并累计全部调用成本。</p>",
        "<h2>证据与复跑</h2><p><a href='clean_summary.csv'>完整集CSV</a> · <a href='stress_summary.csv'>压力CSV</a> · <a href='mci_complementarity.csv'>MCI逐图互补CSV</a> · <a href='results.json'>完整JSON</a> · <a href='model_sources.json'>来源与权重身份</a> · <a href='evidence.zip'>证据包</a>。包含原始预测与指标、协议、部署补充、源码快照和本轮六模型成本，不含数据集、权重或密钥。</p>",
        "<p>报告复跑：<code>python -B -m evaluation.six_model_report</code>。原始结果目录：<code>" + html.escape(str(results['raw_result_bases'])) + "</code>；成本目录：<code>" + html.escape(results['cost_base']) + "</code>。旧四/五模型报告保留。</p>",
    ]
    if "mci_caption_cost" in results:
        caption = results["mci_caption_cost"]["measurement"]
        labels = dict(detect="本附录检测调用", caption="额外描述调用", sequential_total="检测→描述连续两次调用")
        appendix = [
            "<h2>附录：MCI 变化描述的额外工具成本</h2>",
            "<p>六模型主排名只使用 detect。这里单独测同一完整 MCI 实例对相同60对图像执行检测→描述的连续工具调用，二者分别预处理并重算编码特征；不是共享特征优化。描述路径使用原 encoder→encoder_trans→decoder.sample(k=1) 及原词表过滤。不包含LLM或Agent规划。</p>",
            table(["测量范围", "对数", "平均 ms", "中位 ms", "P95 ms", "最长 ms"],
                  [[labels[key], caption["pairs"]] + [fmt(caption["summary"][key][field])
                    for field in ("mean_ms", "median_ms", "p95_ms", "max_ms")]
                   for key in ("detect", "caption", "sequential_total")]),
            f"<p>本附录峰值 allocated {fmt(caption['peak_allocated_mib'])} MiB，reserved {fmt(caption['peak_reserved_mib'])} MiB；加载 {fmt(caption['load_seconds'])} s。顺序总时长是实际外层计时，分项也单独测量；不拿附录的 detect 替换六模型共同成本主表。</p>",
            "<p>60次检测均与本轮全量预测逐像素一致，时长摘要由逐对记录重算，输出文本一并保存在<a href='mci_caption_cost.json'>描述成本原始JSON</a>。这是文本生成成本测量，未计算BLEU/METEOR/ROUGE/CIDEr或检查描述准确率，也不是完整Agent端到端时延。</p>",
        ]
        index = sections.index("<h2>验证、限制与下一步</h2>")
        sections[index:index] = appendix
    style = "body{font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif;color:#202830;margin:auto;max-width:1280px;padding:32px}h1{font-size:28px}h2{font-size:21px;margin-top:40px}.notice{background:#f1f4f6;padding:16px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:9px;text-align:right;border-bottom:1px solid #d9dfe3;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#f4f6f7}img{max-width:100%;height:auto;margin:18px 0}a{color:#235d80}code{overflow-wrap:anywhere;font-size:13px}"
    return "<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>六模型场景适用性评估</title><style>" + style + "</style>" + ''.join(sections) + "</html>"


def write_evidence(out, bases, cost_base, prepared):
    with zipfile.ZipFile(out / "evidence.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.iterdir()):
            if path.is_file() and path.suffix in {".html", ".json", ".csv", ".png"}:
                archive.write(path, "report/" + path.name)
        for suite, model in itertools.product(("clean", "stress"), MODELS):
            for name in ("identity.json", "protocol.json", "metrics.json", "per_image.csv", "predictions.npz", "sessions.json"):
                archive.write(bases[model] / suite / model / name, f"raw/{suite}/{model}/{name}")
        for path in sorted(prepared.glob("*.json")):
            archive.write(path, "prepared/" + path.name)
        for model in MODELS:
            archive.write(cost_base / (model + ".json"), "benchmark/" + model + ".json")
        for model in ("snunet", "mci"):
            extension = bases[model]
            for path in sorted(extension.glob("*.json")):
                archive.write(path, f"extension/{model}/" + path.name)
            snapshot = extension / "source_snapshot"
            if snapshot.is_dir():
                for path in sorted(snapshot.rglob("*")):
                    if path.is_file():
                        archive.write(path, f"extension/{model}/source_snapshot/" + path.relative_to(snapshot).as_posix())
        for path in sorted((ROOT / "evaluation").iterdir()):
            if path.is_file() and path.suffix in {".py", ".json", ".md"}:
                archive.write(path, "evaluation/" + path.name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=OLD_BASE)
    parser.add_argument("--snunet-base", type=Path, default=SNUNET_BASE)
    parser.add_argument("--mci-base", type=Path, default=NEW_BASE)
    parser.add_argument("--cost-base", type=Path, help="Directory containing fresh six-model {model}.json audits")
    parser.add_argument("--model-sources", type=Path, default=ROOT / "evaluation/model_sources.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    base, snunet_base, mci_base, out = (p.resolve() for p in (args.base, args.snunet_base, args.mci_base, args.output))
    cost_base = args.cost_base.resolve() if args.cost_base else mci_base / "benchmark"
    protected = (base, snunet_base, mci_base, ROOT / "reports/model-suitability-20261122", ROOT / "reports/five-model-suitability-20261123")
    if any(out == p or p in out.parents or out in p.parents for p in protected):
        raise ValueError("Report output must be separate from raw results and the frozen four-model report")
    protocol, manifests = load_inputs(base, snunet_base, mci_base)
    supplement = read_json(snunet_base / 'snunet_deployment.json')
    if (supplement['protocol_sha256'] != digest_json(protocol) or supplement['profile'] != 'levir_c16'
            or supplement['converted_weight_sha256'] != frozen_five.SNUNET_WEIGHT_SHA256):
        raise ValueError('SNUNet deployment supplement differs from the frozen C16 profile')
    mci_supplement = read_json(mci_base / 'mci_deployment.json')
    if (mci_supplement['protocol_sha256'] != digest_json(protocol)
            or mci_supplement['profile'] != MCI_PROFILE):
        raise ValueError('MCI deployment supplement differs from the selected original-system profile')
    bases = {m: mci_base if m == "mci" else snunet_base if m == "snunet" else base for m in MODELS}
    costs = {m: read_json(cost_base / (m + ".json")) for m in MODELS}
    window = verify_cost_window(costs)
    caption_path = mci_base / 'mci_caption_cost.json'
    caption_cost = read_json(caption_path)
    data = Path(manifests['clean']['data_root'])
    infos, stress_infos = [manifests[s]['images'] for s in ('clean', 'stress')]
    labels = analyze.read_gt(data, infos)
    stress_labels = analyze.read_gt(data, stress_infos)
    selected = set(protocol['suites']['stress']['clean_reference_names'])
    clean, stress, records, rows_by_model, masks_by_model, provenance = [], [], {}, {}, {}, {}
    for model in MODELS:
        record, rows, masks = verified_suite(bases[model], 'clean', model, protocol, infos, labels)
        if model == 'snunet' and record['identity']['deployment']['supplement_sha256'] != sha256_file(snunet_base / 'snunet_deployment.json'):
            raise ValueError('SNUNet deployment supplement hash differs from accuracy identity')
        if model == 'mci' and record['identity']['deployment']['supplement_sha256'] != sha256_file(mci_base / 'mci_deployment.json'):
            raise ValueError('MCI deployment supplement hash differs from accuracy identity')
        verify_cost(costs[model], record, protocol)
        if model == 'mci':
            verify_caption_cost(caption_cost, record, protocol, sha256_file(cost_base / 'mci.json'))
            for name, expected in caption_cost['evaluation_source_sha256'].items():
                if sha256_file(ROOT / 'evaluation' / name) != expected:
                    raise ValueError('MCI caption audit evaluator source changed: ' + name)
        stress_record, stress_rows, stress_masks = verified_suite(bases[model], 'stress', model, protocol, stress_infos, stress_labels)
        verify_suite_identity(record, stress_record)
        del stress_masks, stress_rows
        summary, cost = record['summary'], costs[model]
        clean.append(dict(model=model, display_name=LABELS[model], **{key: summary[key] for key in ('image_count', 'tp', 'fp', 'fn', 'tn', 'iou', 'f1', 'precision', 'recall')},
                          mean_ms=cost['mean_ms'], median_ms=cost['median_ms'], p95_ms=cost['p95_ms'], cost_max_ms=cost['max_ms'],
                          cost_pairs=60, cost_basis='fresh six-model same-window matched60 serial audit; unfiltered',
                          cost_peak_allocated_mib=cost['peak_allocated_mib'], cost_peak_reserved_mib=cost['peak_reserved_mib'], cost_load_seconds=cost['load_seconds'],
                          full_pass_mean_ms=summary['timing']['mean_inference_pipeline_ms'], full_pass_median_ms=summary['timing']['median_inference_pipeline_ms'],
                          full_pass_p95_ms=summary['timing']['p95_inference_pipeline_ms'], full_pass_max_ms=1000*max(r['elapsed_seconds'] for r in rows),
                          peak_allocated_mib=record['peak_allocated_gpu_mib'], peak_reserved_mib=record['peak_reserved_gpu_mib'],
                          no_building_any_fp_images=summary['no_building']['images_with_any_prediction'], no_building_images=summary['no_building']['image_count'],
                          no_building_fp_pixel_rate=summary['no_building']['false_positive_pixel_rate']))
        matched = aggregate([r for r in rows if r['name'] in selected])
        for transform in TRANSFORMS:
            item = stress_record['summary']['transforms'][transform]
            stress.append(dict(model=model, display_name=LABELS[model], transform=transform, image_count=item['image_count'],
                               clean_matched_iou=matched['iou'], clean_matched_f1=matched['f1'],
                               **{k: item[k] for k in ('tp', 'fp', 'fn', 'tn', 'iou', 'f1', 'precision', 'recall')},
                               iou_delta_pp=100*(item['iou'] - matched['iou']),
                               no_building_any_fp_images=item['no_building']['images_with_any_prediction'],
                               no_building_fp_pixel_rate=item['no_building']['false_positive_pixel_rate']))
        records[model], rows_by_model[model], masks_by_model[model] = record, rows, masks
        provenance[model] = dict(base=str(bases[model]), clean_identity=record['identity'], stress_identity=stress_record['identity'],
                                 clean_identity_sha256=digest_json(record['identity']), stress_identity_sha256=digest_json(stress_record['identity']),
                                 clean_predictions_sha256=record['predictions_sha256'], clean_per_image_sha256=record['per_image_sha256'],
                                 stress_predictions_sha256=stress_record['predictions_sha256'], stress_per_image_sha256=stress_record['per_image_sha256'],
                                 cost_sha256=sha256_file(cost_base / (model + '.json')))
        print('VERIFIED SIX-MODEL ' + model, flush=True)
    gt, pairs, details, detail_rows = labels == 255, [], [], []
    for a, b in itertools.combinations(MODELS, 2):
        pair, _ = analyze.pair_diagnostics(a, b, masks_by_model[a], masks_by_model[b], gt, rows_by_model[a], rows_by_model[b])
        pair['summed_audit_mean_ms'] = costs[a]['mean_ms'] + costs[b]['mean_ms']
        pairs.append(pair)
        if b == 'mci':
            detail, image_rows = mci_detail(a, masks_by_model[a], masks_by_model[b], gt, rows_by_model[a], rows_by_model[b], infos, pair, costs)
            details.append(detail)
            detail_rows.extend(image_rows)
    oracle_rows, selections = [], {m: 0 for m in MODELS}
    for index, info in enumerate(infos):
        chosen = (max(MODELS, key=lambda m: rows_by_model[m][index]['iou']) if info['building_pixels']
                  else min(MODELS, key=lambda m: rows_by_model[m][index]['fp']))
        oracle_rows.append(rows_by_model[chosen][index])
        selections[chosen] += 1
    ranking = sorted(clean, key=lambda r: r['iou'], reverse=True)
    results = dict(schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(), model_order=list(MODELS), model_labels=LABELS,
                   protocol_sha256=digest_json(protocol), protocol=protocol, model_count=6, clean_pairs_per_model=1929,
                   stress_observations_per_model=180, clean=clean, stress=stress,
                   pair_diagnostics=pairs, mci_complementarity=details, cost_audit_window=window, snunet_deployment=supplement, mci_deployment=mci_supplement,
                   mci_caption_cost=dict(origin=str(caption_path), sha256=sha256_file(caption_path), measurement=caption_cost,
                       interpretation='Separate original-tool caption cost on matched60, actual detect then caption calls with repeated encoding; not part of six-detector ranking or caption-quality/Agent evaluation.'),
                   offline_per_image_oracle=dict(summary=aggregate(oracle_rows), selections=selections,
                       interpretation='Uses GT: max positive-tile IoU / min negative-tile FP, ties in model_order. Diagnostic only; not a global micro-IoU upper bound or deployable Agent.'),
                   limitations=protocol['limits'], raw_result_bases={m: str(bases[m]) for m in MODELS}, cost_base=str(cost_base), provenance=provenance,
                   observations=dict(clean_iou_ranking=[r['model'] for r in ranking], leader_margin_over_second_pp=100*(ranking[0]['iou']-ranking[1]['iou']),
                                     fastest_measured_pipeline=min(clean, key=lambda r: r['mean_ms'])['model'],
                                     fewest_negative_images_with_any_fp=min(clean, key=lambda r: r['no_building_any_fp_images'])['model'],
                                     stress_iou_leaders={t: max((r for r in stress if r['transform'] == t), key=lambda r: r['iou'])['model'] for t in TRANSFORMS},
                                     interpretation='Fixed-profile point estimates; no significance test, independent OOD or Agent gain established.'))
    out.mkdir(parents=True, exist_ok=True)
    sources = read_json(args.model_sources)
    sources.setdefault('models', {}).setdefault('snunet', dict(
        display_name=LABELS['snunet'], profile='levir_c16', pretrained_dataset='LEVIR-CD',
        weights=records['snunet']['identity']['weights'], source=supplement['source'],
        normalization=supplement['normalization'], output=supplement['output']))
    sources['six_model_exact_evaluation_identities'] = provenance
    sources['six_model_display_names'] = LABELS
    sources['models']['mci'] = dict(display_name=LABELS['mci'], profile=MCI_PROFILE,
        pretrained_dataset='LEVIR-MCI', weights=records['mci']['identity']['weights'],
        source=records['mci']['identity']['model_source_sha256'], deployment=mci_supplement)
    write_json(out / 'model_sources.json', sources)
    write_json(out / 'mci_deployment.json', mci_supplement)
    shutil.copy2(caption_path, out / 'mci_caption_cost.json')
    write_json(out / 'snunet_deployment.json', supplement)
    imported = mci_base / 'imported_accuracy_provenance.json'
    if imported.exists():
        shutil.copy2(imported, out / imported.name)
    old_blur = base / 'ddpm_blur_repeat_audit.json'
    if old_blur.exists():
        audit = read_json(old_blur)
        if (audit['full_decoder_feature_vs_pruned_logits_max_abs_diff'] != 0
                or not all(r['clean_repeated_mask_equal'] and r['blur_repeated_mask_equal'] for r in audit['repeated_cases'])):
            raise ValueError('Existing DDPM blur audit did not pass')
        results['existing_ddpm_blur_repeat_audit'] = dict(origin=str(old_blur), audit=audit, interpretation='Reused frozen evidence, not a new six-model rerun.')
        shutil.copy2(old_blur, out / old_blur.name)
        old_image = base / 'ddpm_blur_repeat_audit.png'
        if old_image.exists():
            shutil.copy2(old_image, out / old_image.name)
    render_charts(out, clean, stress, pairs, details)
    write_json(out / 'results.json', results)
    analyze.write_csv(out / 'clean_summary.csv', clean)
    analyze.write_csv(out / 'stress_summary.csv', stress)
    analyze.write_csv(out / 'mci_complementarity.csv', detail_rows)
    (out / 'report.html').write_text(render_report(results, records), encoding='utf-8')
    write_evidence(out, bases, cost_base, base / 'prepared')
    print('SIX-MODEL REPORT ' + str(out / 'report.html'), flush=True)
    return results


if __name__ == '__main__':
    main()
