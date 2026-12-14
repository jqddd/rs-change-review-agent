"""Verify frozen four-model results plus SNUNet; write a separate five-model report.

This module deliberately owns its model order and charts.  It never changes the
four-model constants or calls the original report entry point.  All prediction
verification and pair definitions reuse evaluation.analyze/core.
"""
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
from .core import (ROOT, aggregate, digest_json, read_json, score_prediction,
                   sha256_file, summarize, write_json)

MODELS = ("ddpm_cd", "changeformer", "bit", "tinycd", "snunet")
LABELS = dict(analyze.LABELS, snunet="SNUNet-CD C16")
TRANSFORMS = ("shift_4_4", "blur_1_5", "noise_10")
OLD_BASE = ROOT / "work/model-suitability-eval-20261122"
NEW_BASE = ROOT / "work/snunet-unified-eval-20261123"
DEFAULT_OUTPUT = ROOT / "reports/five-model-suitability-20261123"
FROZEN_PROTOCOL_SHA256 = "daf1b124777a53c577f79d8c64466784d8782ca808a5600957d2326abd6f179f"
SNUNET_WEIGHT_SHA256 = "314d74b0b16261e6d0917b995673de660c7b13e02e475aeec019dca9e98ef671"
CORRECTIONS = ("snunet_corrects_base_fn_pixels", "snunet_adds_fp_pixels",
               "base_corrects_snunet_fn_pixels", "base_adds_fp_pixels")


def load_inputs(base, snunet_base):
    """The old protocol is authoritative, including its original manifest paths."""
    protocol = read_json(base / "prepared/protocol.json")
    if digest_json(protocol) != FROZEN_PROTOCOL_SHA256:
        raise ValueError("Five-model report requires the unchanged original protocol SHA256")
    manifests = {}
    for suite in ("clean", "stress"):
        spec = protocol["suites"][suite]
        manifest = read_json(base / "prepared" / spec["manifest"])
        if digest_json(manifest) != spec["manifest_sha256"]:
            raise ValueError("Changed frozen manifest: " + suite)
        infos = manifest["images"]
        if (len(infos) != spec["pairs"] or manifest["pairs"] != len(infos)
                or [r["index"] for r in infos] != list(range(len(infos)))
                or len({r["name"] for r in infos}) != len(infos)):
            raise ValueError("Incomplete/duplicate/reordered manifest: " + suite)
        manifests[suite] = manifest
    if (protocol["suites"]["clean"]["pairs"] != 1929
            or protocol["suites"]["stress"]["pairs"] != 180
            or set(protocol["suites"]["stress"]["transforms"]) != set(TRANSFORMS)):
        raise ValueError("Expected the frozen 1929 clean / 180 stress protocol")
    selected = protocol["suites"]["stress"]["clean_reference_names"]
    clean_names = [r["name"] for r in manifests["clean"]["images"]]
    if len(selected) != 60 or len(set(selected)) != 60 or selected != [n for n in clean_names if n in set(selected)]:
        raise ValueError("Expected 60 distinct clean references in original order")
    for transform in TRANSFORMS:
        rows = [r for r in manifests["stress"]["images"] if r["transform"] == transform]
        if [r["source_name"] for r in rows] != selected:
            raise ValueError("Stress observations do not match frozen clean60: " + transform)
    # A copied prepared directory is optional.  If supplied, it must be identical.
    for name, expected in [("protocol.json", protocol)] + [
            (protocol["suites"][s]["manifest"], manifests[s]) for s in ("clean", "stress")]:
        candidate = snunet_base / "prepared" / name
        if candidate.exists() and digest_json(read_json(candidate)) != digest_json(expected):
            raise ValueError("SNUNet prepared inputs differ: " + str(candidate))
    return protocol, manifests


def verify_semantics(rows, masks, labels, infos):
    """Recompute every metric and metadata field, beyond four building counts."""
    if not (len(rows) == len(masks) == len(labels) == len(infos)):
        raise ValueError("Prediction/CSV/label/manifest length mismatch")
    analyze.verify_confusions(rows, masks, labels)
    for row, mask, label, info in zip(rows, masks, labels, infos):
        elapsed = row["elapsed_seconds"]
        if not np.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Invalid inference timing: " + info["name"])
        expected = score_prediction(mask, label, info, elapsed)
        if any(key not in row or row[key] != value for key, value in expected.items()):
            changed = [key for key, value in expected.items() if row.get(key) != value]
            raise ValueError("Recomputed mask/CSV/manifest mismatch: " + info["name"] + " " + ",".join(changed))
    return summarize(rows)


def verified_suite(base, suite, model, protocol, infos, labels):
    record, rows, masks = analyze.verified_result(base, suite, model, protocol, infos)
    directory = base / suite / model
    if digest_json(record["protocol"]) != digest_json(protocol):
        raise ValueError("Embedded result protocol differs: " + str(directory))
    if digest_json(read_json(directory / "identity.json")) != digest_json(record["identity"]):
        raise ValueError("identity.json differs from result identity: " + str(directory))
    if digest_json(read_json(directory / "protocol.json")) != digest_json(protocol):
        raise ValueError("Result protocol.json differs: " + str(directory))
    if model == "snunet" and (
            record["identity"].get("deployment", {}).get("profile") != "levir_c16"
            or [w["sha256"] for w in record["identity"].get("weights", [])] != [SNUNET_WEIGHT_SHA256]):
        raise ValueError("Report requires the fixed SNUNet-CD C16 checkpoint/profile")
    recomputed = verify_semantics(rows, masks, labels, infos)
    if digest_json(recomputed) != digest_json(record["summary"]):
        raise ValueError("Recomputed summary differs: " + str(directory))
    return record, rows, masks.astype(bool, copy=False)


def verify_suite_identity(clean_record, stress_record):
    # Suite and protocol are expected to differ only in the suite name.
    clean = dict(clean_record["identity"])
    stress = dict(stress_record["identity"])
    clean.pop("suite")
    stress.pop("suite")
    if digest_json(clean) != digest_json(stress):
        raise ValueError("Clean/stress model profile differs: " + clean["model"])


def verify_cost(cost, record, protocol):
    """Bind a fresh audit to accuracy masks and recalculate unfiltered timings."""
    identity = record["identity"]
    model = identity["model"]
    if (cost["model"] != model or cost["protocol_sha256"] != digest_json(protocol)
            or cost["accuracy_identity_sha256"] != digest_json(identity)
            or cost["pairs"] != 60 or cost["all_masks_equal_full_pass"] is not True):
        raise ValueError("Cost audit identity/count/prediction mismatch: " + model)
    expected = protocol["suites"]["stress"]["clean_reference_names"]
    rows = cost["rows"]
    if ([r["name"] for r in rows] != expected
            or not all(r["matches_full_pass"] is True for r in rows)):
        raise ValueError("Cost audit clean60 order/prediction mismatch: " + model)
    if (digest_json(cost["environment"]) != digest_json(identity["environment"])
            or digest_json(cost["source_sha256"]) != digest_json(identity["model_source_sha256"])):
        raise ValueError("Cost audit environment/source differs: " + model)
    if "weights" in cost and digest_json(cost["weights"]) != digest_json(identity["weights"]):
        raise ValueError("Cost audit weights differ: " + model)
    if model == "snunet" and "profile" in cost and cost["profile"] != "levir_c16":
        raise ValueError("Cost audit SNUNet profile differs")
    values = 1000 * np.asarray([r["elapsed_seconds"] for r in rows], np.float64)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Invalid audit timings: " + model)
    observed = dict(mean_ms=float(values.mean()), median_ms=float(np.median(values)),
                    p95_ms=float(np.percentile(values, 95)), max_ms=float(values.max()))
    if any(not np.isclose(cost[k], v, rtol=1e-10, atol=1e-8) for k, v in observed.items()):
        raise ValueError("Cost audit statistics differ from raw timings: " + model)
    for field in ("peak_allocated_mib", "peak_reserved_mib", "load_seconds"):
        if not np.isfinite(cost[field]) or cost[field] < 0:
            raise ValueError("Invalid cost audit resource value: " + model)
    return observed


def verify_cost_window(costs):
    """Reject cross-day, distant or overlapping runs masquerading as a fresh audit."""
    if set(costs) != set(MODELS):
        raise ValueError("Exactly five fresh cost audits are required")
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
        raise ValueError("Five costs must be measured in one local day / 12-hour window")
    if any(end > next_begin for (_, end, _), (next_begin, _, _) in zip(intervals, intervals[1:])):
        raise ValueError("Cost audits overlap; serialized model processes are required")
    environments = {digest_json(cost["environment"]) for cost in costs.values()}
    if len(environments) != 1:
        raise ValueError("Five cost audits must share an identical environment")
    return dict(started_utc=intervals[0][0].isoformat(), finished_utc=intervals[-1][1].isoformat(),
                local_date=str(next(iter(dates))), timezone="Asia/Shanghai", audit_id=next(iter(audit_ids)),
                models_in_measured_order=[r[2] for r in intervals], pairs_per_model=60,
                interpretation="Fresh same-window serialized matched60 measurements; no latency filtering.")


def snunet_detail(base_model, base_masks, snunet_masks, gt, rows_base, rows_snunet, infos, pair, costs):
    """Explain both directions; never report rescued FN without the added FP."""
    per_image, union_rows, intersection_rows = [], [], []
    for a, b, truth, row, other, info in zip(base_masks, snunet_masks, gt, rows_base, rows_snunet, infos):
        rescued = int(np.count_nonzero(truth & ~a & b))
        added = int(np.count_nonzero(~truth & ~a & b))
        lost = int(np.count_nonzero(truth & a & ~b))
        removed = int(np.count_nonzero(~truth & a & ~b))
        per_image.append(dict(base_model=base_model, candidate_model="snunet", name=info["name"],
                              group=info["group"], building_size_group=info["building_size_group"],
                              snunet_corrects_base_fn_pixels=rescued, snunet_adds_fp_pixels=added,
                              base_corrects_snunet_fn_pixels=lost, base_adds_fp_pixels=removed,
                              base_iou=row["iou"], snunet_iou=other["iou"],
                              base_fp=row["fp"], snunet_fp=other["fp"]))
        union_rows.append(dict(tp=row["tp"] + rescued, fp=row["fp"] + added,
                               fn=row["fn"] - rescued, tn=row["tn"] - added))
        intersection_rows.append(dict(tp=row["tp"] - lost, fp=row["fp"] - removed,
                                      fn=row["fn"] + lost, tn=row["tn"] + removed))
    totals = {key: sum(r[key] for r in per_image) for key in CORRECTIONS}
    expected = dict(zip(CORRECTIONS, [pair[k] for k in (
        "b_corrects_a_fn_pixels", "b_adds_fp_pixels", "a_corrects_b_fn_pixels", "a_adds_fp_pixels")]))
    if totals != expected:
        raise ValueError("SNUNet detailed direction disagrees with pair diagnostic")
    def group_summary(indices):
        return dict(image_count=len(indices), **{k: sum(per_image[i][k] for i in indices) for k in CORRECTIONS},
                    base=aggregate([rows_base[i] for i in indices]),
                    snunet=aggregate([rows_snunet[i] for i in indices]),
                    fixed_union_diagnostic=aggregate([union_rows[i] for i in indices]),
                    fixed_intersection_diagnostic=aggregate([intersection_rows[i] for i in indices]))
    groups = {group: group_summary([i for i, r in enumerate(infos) if r["group"] == group])
              for group in ("building_positive", "no_annotated_change", "road_only")}
    areas = {area: group_summary([i for i, r in enumerate(infos) if r["building_size_group"] == area])
             for area in ("none", "small_le_1pct", "medium_le_5pct", "large_gt_5pct")}
    detail = dict(base_model=base_model, candidate_model="snunet", scope="clean full 1929 pairs", **totals,
                  shared_fn_pixels=pair["shared_fn_pixels"], shared_fp_pixels=pair["shared_fp_pixels"],
                  fixed_union_diagnostic=pair["fixed_union_diagnostic"],
                  fixed_intersection_diagnostic=pair["fixed_intersection_diagnostic"],
                  positive_image_iou_wins=pair["positive_image_iou_wins"],
                  negative_image_fewer_fp_wins=pair["negative_image_fewer_fp_wins"],
                  by_group=groups, by_building_size=areas,
                  summed_audit_mean_ms=costs[base_model]["mean_ms"] + costs["snunet"]["mean_ms"],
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
        bars = ax.bar(names, values, color=["#315b78"] * 4 + ["#ae643c"])
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=25)
        ax.set_ylim(0, max(values) * 1.22)
        for bar, value in zip(bars, values):
            ax.annotate(f"{value:.2f}", (bar.get_x() + bar.get_width()/2, value),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    fig.suptitle("Five fixed LEVIR profiles | accuracy/memory: 1,929 pairs | cost: same-window clean60 | batch1 FP32")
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
    x = np.arange(4)
    peer_names = [LABELS[d["base_model"]] for d in details]
    for ax, keys, title in [(axes[0], CORRECTIONS[:2], "Adding SNUNet to each base mask"),
                            (axes[1], CORRECTIONS[2:], "Adding each base to the SNUNet mask")]:
        ax.bar(x - .18, [d[keys[0]] for d in details], width=.36, color="#28785b", label="Corrected FN pixels")
        ax.bar(x + .18, [d[keys[1]] for d in details], width=.36, color="#b45f4c", label="Added FP pixels")
        ax.set_xticks(x, peer_names)
        ax.set_title(title, loc="left")
        ax.set_ylabel("Pixels across 1,929 clean pairs")
        ax.tick_params(axis="x", rotation=15)
        ax.legend(frameon=False, fontsize=8)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    fig.suptitle("SNUNet-CD C16 complementarity | both directions and FP cost | offline diagnostics only")
    fig.savefig(out / "snunet_complementarity.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), constrained_layout=True)
    names = [LABELS[p["a"]] + " + " + LABELS[p["b"]] for p in pairs]
    for ax, key, title in [(axes[0], "fixed_union_diagnostic", "Fixed union (OR)"),
                            (axes[1], "fixed_intersection_diagnostic", "Fixed intersection (AND)")]:
        values = [100 * p[key]["iou"] for p in pairs]
        ax.barh(names, values, color=["#ae643c" if p["b"] == "snunet" else "#315b78" for p in pairs])
        ax.invert_yaxis()
        ax.set_title(title, loc="left")
        ax.set_xlabel("Global foreground IoU (%)")
        ax.set_xlim(0, 100)
        for i, value in enumerate(values):
            ax.text(value + .5, i, f"{value:.2f}", va="center", fontsize=8)
    fig.suptitle("All 10 model pairs | both models must run; summed cost | no fusion policy selected")
    fig.savefig(out / "pair_fusion_diagnostics.png")
    plt.close(fig)


def render_report(results, records):
    clean, stress, pairs = (results[k] for k in ("clean", "stress", "pair_diagnostics"))
    details = results["snunet_complementarity"]
    fmt, table = analyze.fmt, analyze.table
    ranking = sorted(clean, key=lambda r: r["iou"], reverse=True)
    fastest = min(clean, key=lambda r: r["mean_ms"])
    alarms = min(clean, key=lambda r: r["no_building_any_fp_images"])
    snunet = next(r for r in clean if r["model"] == "snunet")
    window = results["cost_audit_window"]
    sections = ["<h1>五模型建筑变化场景适用性评估</h1>",
        "<p>DDPM-CD、ChangeFormer、BIT、TinyCD、SNUNet-CD C16 · LEVIR-MCI 官方测试列表 1,929 对 · 固定压力 180 对/模型 · 2026-11-23</p>",
        "<p class='notice'>同源地理或样本重叠尚未排除；本报告不是独立域外泛化、论文原始指标复现或 Agent 收益证明。旧四模型的全量/压力结果与协议保持原样，SNUNet 使用相同协议新增评估；五个成本来自本轮同一窗口的串行 matched60 重测。</p>",
        "<h2>本轮观察</h2>",
        f"<p>建筑前景 IoU 点估计最高为 {LABELS[ranking[0]['model']]}（{fmt(100*ranking[0]['iou'])}%）；第二名 {LABELS[ranking[1]['model']]}，相差 {fmt(100*(ranking[0]['iou']-ranking[1]['iou']))} 个百分点。SNUNet-CD C16 的 IoU 为 {fmt(100*snunet['iou'], 4)}%，F1 为 {fmt(100*snunet['f1'], 4)}%。这些是本批固定图像和权重的点估计，未检验统计显著性，不代表普遍排名。</p>",
        f"<p>同窗口 clean60 的最低平均 detect 耗时为 {LABELS[fastest['model']]}（{fmt(fastest['mean_ms'])} ms/对）；建筑负样本任意误报图最少为 {LABELS[alarms['model']]}（{alarms['no_building_any_fp_images']}/{alarms['no_building_images']}）。SNUNet 的漏检补充与新增误报需同时衡量，详见下方四组方向化互补诊断。</p>",
        "<p>不根据这批测试标签选择阈值、权重、融合方式或调度策略。未来若设计规则或 Agent，应先在独立开发集冻结可观测触发条件，再在独立保留集评估完整流程并累计每次模型调用成本。</p>",
        "<h2>完整测试集：五个模型</h2>",
        table(["模型", "对数", "IoU %", "F1 %", "Precision %", "Recall %", "clean60均时 ms", "P95 ms", "全量峰值 allocated MiB", "全量峰值 reserved MiB"],
              [[LABELS[r['model']], r['image_count']] + [fmt(100*r[k]) for k in ('iou', 'f1', 'precision', 'recall')]
               + [fmt(r[k]) for k in ('mean_ms', 'p95_ms', 'peak_allocated_mib', 'peak_reserved_mib')] for r in clean]),
        "<img src='clean_comparison.png' alt='五模型完整集精度、同窗口成本与全量显存'>",
        "<p>先累计全量像素 TP/FP/FN/TN，再计算建筑前景 IoU/F1；不是逐图平均 IoU 或 MIoU。首通道 255 为建筑正类，128 道路和 0 背景均为负类。原生 256×256、batch1 FP32、TF32 关闭、2 CPU 线程、三次预热；无增强、调阈值或参数选择。SNUNet 固定官方 C16/ECAM 版本；RGB像素减均值[123.675,116.28,103.53]并除标准差[58.395,57.12,57.375]，两类logits取argmax。完整固定部署见<a href='snunet_deployment.json'>SNUNet补充协议</a>。历史82.3912%仅作背景，本轮独立重算结果为准。</p>",
        "<h2>同窗口 matched60 成本复测</h2>",
        f"<p>五个模型均使用压力协议预先指定的相同60张原图，保持原顺序；串行独立进程、各测一轮、不剔除时长。窗口：{html.escape(window['started_utc'])} 至 {html.escape(window['finished_utc'])}；本地日期 {html.escape(window['local_date'])}。每张重复预测均与对应全量 mask 逐像素一致，摘要时长从60条原始记录重算。</p>",
        "<p>matched60 按三个 GT 组各取20对，是固定分层短测。该60对的成本分布不等于完整1929对工作负载的成本分布；本轮均时仅用于同批输入与同一窗口的模型比较。</p>",
        "<p>计时覆盖 detect 的读图、预处理、推理和返回 CPU mask，GPU 前后同步；排除加载、标签、指标、落盘、预热和 LLM。显存是 PyTorch allocated/reserved，包含模型驻留，不是 nvidia-smi 总显存。全量峰值用于主图，同窗口短测峰值另列；完整时长保留原始中断/异常等待，主速度比较使用本轮 matched60。</p>",
        table(["模型", "成本对数", "中位 ms", "最长 ms", "短测 allocated MiB", "短测 reserved MiB", "加载 s"],
              [[LABELS[r['model']], r['cost_pairs']] + [fmt(r[k]) for k in ('median_ms', 'cost_max_ms', 'cost_peak_allocated_mib', 'cost_peak_reserved_mib', 'cost_load_seconds')] for r in clean]),
        table(["模型", "全量均时 ms（保留中断）", "全量中位 ms", "全量P95 ms", "全量最长 ms"],
              [[LABELS[r['model']]] + [fmt(r[k]) for k in ('full_pass_mean_ms', 'full_pass_median_ms', 'full_pass_p95_ms', 'full_pass_max_ms')] for r in clean]),
        "<h2>建筑负样本误报</h2>",
        table(["模型", "任意FP图 / 1051", "FP像素率 %", "无标注变化任意FP图 / 953", "仅道路任意FP图 / 98"],
              [[LABELS[r['model']], str(r['no_building_any_fp_images']) + ' / ' + str(r['no_building_images']), fmt(100*r['no_building_fp_pixel_rate']),
                records[r['model']]['summary']['groups']['no_annotated_change']['negative_diagnostics']['images_with_any_prediction'],
                records[r['model']]['summary']['groups']['road_only']['negative_diagnostics']['images_with_any_prediction']] for r in clean]),
        "<p>878张建筑正样本、953张无标注变化、98张仅道路。任意FP图只要求出现1个建筑预测正像素，并非业务报警阈值；负样本仅表示没有标注建筑变化，可能存在未标注变化。详细分组与面积档位见原始 metrics.json。</p>",
        "<h2>同定义固定压力：180 对/模型</h2>",
        "<p>官方列表每个 GT 组前20张，共60张。只改变 B：向右/下平移4像素并复制边缘、高斯模糊 radius1.5、RGB高斯噪声σ10。A和原场景GT保持不变；每个变换与相同60张原图比较，总计180次新增预测/模型。不是随机代表性样本，不外推总体鲁棒性。</p>",
        table(["模型", "扰动", "对数", "同60原图 IoU %", "受扰 IoU %", "差值 pp", "受扰 F1 %"],
              [[LABELS[r['model']], r['transform'], r['image_count'], fmt(100*r['clean_matched_iou']), fmt(100*r['iou']), fmt(r['iou_delta_pp']), fmt(100*r['f1'])] for r in stress]),
        "<img src='stress_comparison.png' alt='五模型固定压力与匹配原图结果'>",
        "<h2>SNUNet 对 TinyCD、ChangeFormer 等模型的互补性</h2>",
        "<p>以下把每个旧模型作为基线，SNUNet 作为候选。补漏检与新增FP均为全量1929对的像素数；反方向同列，避免把双模型代价或误报代价隐藏在补漏数字中。TinyCD 与 ChangeFormer 的详细 GT 分组、建筑面积档位与前10个补漏/新增FP案例均保存于 results.json；逐图数字另见互补CSV。</p>",
        table(["基线", "SNUNet补基线FN", "SNUNet新增FP", "基线补SNUNet FN", "基线新增FP", "共享FN", "共享FP", "双模型均时之和 ms"],
              [[LABELS[d['base_model']]] + [d[k] for k in CORRECTIONS] + [d['shared_fn_pixels'], d['shared_fp_pixels'], fmt(d['summed_audit_mean_ms'])] for d in details]),
        "<img src='snunet_complementarity.png' alt='SNUNet与其他四个模型双向补漏及新增误报'>",
        "<h2>全部十对 OR / AND 离线诊断</h2>",
        table(["A", "B", "B补A漏检", "B新增FP", "A补B漏检", "A新增FP", "OR IoU %", "AND IoU %"],
              [[LABELS[p['a']], LABELS[p['b']]] + [p[k] for k in ('b_corrects_a_fn_pixels', 'b_adds_fp_pixels', 'a_corrects_b_fn_pixels', 'a_adds_fp_pixels')]
               + [fmt(100*p[k]['iou']) for k in ('fixed_union_diagnostic', 'fixed_intersection_diagnostic')] for p in pairs]),
        "<img src='pair_fusion_diagnostics.png' alt='全部十对固定union和intersection IoU'>",
        "<p>OR/AND 是固定事后诊断，两个模型都必须运行，成本相加。双模型均时之和来自两个单模型实测均值，不是已经实测的融合工作流或 Agent 时延。GT 逐图择优 oracle 只用于描述互补空间，不是全局 micro-IoU 的最优上界，也不是可部署的策略收益。</p>",
        "<h2>验证与限制</h2>",
        "<p>每模型两套结果均检查 COMPLETE、协议、identity、NPZ/CSV SHA256、名字/顺序与二值 mask；标签 SHA256 对照原冻结 manifest；逐张从 mask 和 GT 重算所有计数、分组、道路/背景误报、逐图指标和汇总。clean/stress 的模型来源、权重与运行环境必须一致；新60成本与该模型的准确率 identity 绑定，五模型环境和时段共同校验。</p>",
        "<ul>" + ''.join('<li>' + html.escape(limit) + '</li>' for limit in results['limitations']) + "</ul>",
        "<p>旧 DDPM 模糊复核作为已有证据保留，不算本轮新实验；本报告不重新解释其模型名称或预设抗模糊能力。为保持旧四模型报告完整，本报告独立生成，不覆盖旧报告。</p>",
        "<h2>证据与复跑</h2><p><a href='clean_summary.csv'>完整集CSV</a> · <a href='stress_summary.csv'>压力CSV</a> · <a href='snunet_complementarity.csv'>SNUNet逐图互补CSV</a> · <a href='results.json'>全部JSON</a> · <a href='model_sources.json'>五模型准确率身份与来源</a> · <a href='evidence.zip'>证据包</a>。证据包含两套原始结果、共同协议、新五模型成本和分析源码，不含数据集、模型权重和密钥。</p>",
        "<p>复跑报告：<code>python -B -m evaluation.five_model_report</code>。原结果目录：<code>" + html.escape(str(results['raw_result_bases'])) + "</code>；成本目录：<code>" + html.escape(results['cost_base']) + "</code>。报告省略案例拼图，避免混用原四模型版式。</p>"]
    style = "body{font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif;color:#202830;margin:auto;max-width:1280px;padding:32px}h1{font-size:28px}h2{font-size:21px;margin-top:40px}.notice{background:#f1f4f6;padding:16px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:9px;text-align:right;border-bottom:1px solid #d9dfe3;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#f4f6f7}img{max-width:100%;height:auto;margin:18px 0}a{color:#235d80}code{overflow-wrap:anywhere;font-size:13px}"
    return "<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>五模型场景适用性评估</title><style>" + style + "</style>" + ''.join(sections) + "</html>"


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
        extension = bases['snunet']
        for name in ('snunet_deployment.json', 'imported_accuracy_provenance.json', 'protocol_audit.json', 'historical_c16_comparison.json'):
            path = extension / name
            if path.is_file():
                archive.write(path, 'extension/' + name)
        snapshot = extension / 'source_snapshot'
        if snapshot.is_dir():
            for path in sorted(snapshot.rglob('*')):
                if path.is_file():
                    archive.write(path, 'extension/source_snapshot/' + path.relative_to(snapshot).as_posix())
        for path in sorted((ROOT / "evaluation").iterdir()):
            if path.is_file() and path.suffix in {".py", ".json", ".md"}:
                archive.write(path, "evaluation/" + path.name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=OLD_BASE)
    parser.add_argument("--snunet-base", type=Path, default=NEW_BASE)
    parser.add_argument("--cost-base", type=Path, help="Directory containing fresh five-model {model}.json audits")
    parser.add_argument("--model-sources", type=Path, default=ROOT / "evaluation/model_sources.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    base, snunet_base, out = (p.resolve() for p in (args.base, args.snunet_base, args.output))
    cost_base = args.cost_base.resolve() if args.cost_base else snunet_base / "benchmark"
    protected = (base, snunet_base, ROOT / "reports/model-suitability-20261122")
    if any(out == p or p in out.parents or out in p.parents for p in protected):
        raise ValueError("Report output must be separate from raw results and the frozen four-model report")
    protocol, manifests = load_inputs(base, snunet_base)
    supplement = read_json(snunet_base / 'snunet_deployment.json')
    if (supplement['protocol_sha256'] != digest_json(protocol) or supplement['profile'] != 'levir_c16'
            or supplement['converted_weight_sha256'] != SNUNET_WEIGHT_SHA256):
        raise ValueError('SNUNet deployment supplement differs from the frozen C16 profile')
    bases = {m: snunet_base if m == "snunet" else base for m in MODELS}
    costs = {m: read_json(cost_base / (m + ".json")) for m in MODELS}
    window = verify_cost_window(costs)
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
        verify_cost(costs[model], record, protocol)
        stress_record, stress_rows, stress_masks = verified_suite(bases[model], 'stress', model, protocol, stress_infos, stress_labels)
        verify_suite_identity(record, stress_record)
        del stress_masks, stress_rows
        summary, cost = record['summary'], costs[model]
        clean.append(dict(model=model, display_name=LABELS[model], **{key: summary[key] for key in ('image_count', 'tp', 'fp', 'fn', 'tn', 'iou', 'f1', 'precision', 'recall')},
                          mean_ms=cost['mean_ms'], median_ms=cost['median_ms'], p95_ms=cost['p95_ms'], cost_max_ms=cost['max_ms'],
                          cost_pairs=60, cost_basis='fresh five-model same-window matched60 serial audit; unfiltered',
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
        print('VERIFIED FIVE-MODEL ' + model, flush=True)
    gt, pairs, details, detail_rows = labels == 255, [], [], []
    for a, b in itertools.combinations(MODELS, 2):
        pair, _ = analyze.pair_diagnostics(a, b, masks_by_model[a], masks_by_model[b], gt, rows_by_model[a], rows_by_model[b])
        pair['summed_audit_mean_ms'] = costs[a]['mean_ms'] + costs[b]['mean_ms']
        pairs.append(pair)
        if b == 'snunet':
            detail, image_rows = snunet_detail(a, masks_by_model[a], masks_by_model[b], gt, rows_by_model[a], rows_by_model[b], infos, pair, costs)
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
                   protocol_sha256=digest_json(protocol), protocol=protocol, model_count=5, clean_pairs_per_model=1929,
                   stress_observations_per_model=180, clean=clean, stress=stress,
                   pair_diagnostics=pairs, snunet_complementarity=details, cost_audit_window=window, snunet_deployment=supplement,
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
    sources['five_model_exact_evaluation_identities'] = provenance
    sources['five_model_display_names'] = LABELS
    write_json(out / 'model_sources.json', sources)
    write_json(out / 'snunet_deployment.json', supplement)
    imported = snunet_base / 'imported_accuracy_provenance.json'
    if imported.exists():
        shutil.copy2(imported, out / imported.name)
    old_blur = base / 'ddpm_blur_repeat_audit.json'
    if old_blur.exists():
        audit = read_json(old_blur)
        if (audit['full_decoder_feature_vs_pruned_logits_max_abs_diff'] != 0
                or not all(r['clean_repeated_mask_equal'] and r['blur_repeated_mask_equal'] for r in audit['repeated_cases'])):
            raise ValueError('Existing DDPM blur audit did not pass')
        results['existing_ddpm_blur_repeat_audit'] = dict(origin=str(old_blur), audit=audit, interpretation='Reused frozen evidence, not a new five-model rerun.')
        shutil.copy2(old_blur, out / old_blur.name)
        old_image = base / 'ddpm_blur_repeat_audit.png'
        if old_image.exists():
            shutil.copy2(old_image, out / old_image.name)
    render_charts(out, clean, stress, pairs, details)
    write_json(out / 'results.json', results)
    analyze.write_csv(out / 'clean_summary.csv', clean)
    analyze.write_csv(out / 'stress_summary.csv', stress)
    analyze.write_csv(out / 'snunet_complementarity.csv', detail_rows)
    (out / 'report.html').write_text(render_report(results, records), encoding='utf-8')
    write_evidence(out, bases, cost_base, base / 'prepared')
    print('FIVE-MODEL REPORT ' + str(out / 'report.html'), flush=True)
    return results


if __name__ == '__main__':
    main()
