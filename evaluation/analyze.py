"""Verify all outputs and produce offline suitability evidence; no deployable router."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import html
import itertools
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
from PIL import Image

from .core import (ROOT, MODEL_NAMES, aggregate, counts, digest_json, read_json,
                   sha256_file, summarize, validate_prediction, write_json)

LABELS = {"ddpm_cd": "DDPM-CD", "changeformer": "ChangeFormer", "bit": "BIT", "tinycd": "TinyCD"}


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    int_keys = ("index", "building_pixels", "road_pixels", "predicted_pixels", "tp", "fp", "fn", "tn",
                "any_tp", "any_fp", "any_fn", "any_tn", "road_fp_pixels", "background_fp_pixels")
    for row in rows:
        for key in int_keys:
            row[key] = int(row[key])
        row["elapsed_seconds"] = float(row["elapsed_seconds"])
        for key in ("iou", "f1", "precision", "recall", "specificity", "pixel_accuracy"):
            row[key] = float(row[key]) if row[key] else None
    return rows


def verified_result(base, suite, model, protocol, infos):
    path = base / suite / model
    record = read_json(path / "metrics.json")
    if (record["status"] != "COMPLETE" or record["identity"]["protocol_sha256"] != digest_json(protocol)
            or record["identity"]["model"] != model or record["identity"]["suite"] != suite):
        raise ValueError(f"Incomplete/changed protocol: {path}")
    for name, key in (("predictions.npz", "predictions_sha256"), ("per_image.csv", "per_image_sha256")):
        if sha256_file(path / name) != record[key]:
            raise ValueError(f"Output hash mismatch: {path / name}")
    with np.load(path / "predictions.npz", allow_pickle=False) as saved:
        if saved["names"].tolist() != [row["name"] for row in infos]:
            raise ValueError(f"Output order mismatch: {path}")
        if saved["protocol_sha256"].item() != digest_json(protocol):
            raise ValueError("NPZ protocol differs")
        if saved["identity_sha256"].item() != digest_json(record["identity"]):
            raise ValueError("NPZ model identity differs")
        masks = saved["masks"].copy()
    rows = csv_rows(path / "per_image.csv")
    if len(rows) != len(infos) or len(masks) != len(infos):
        raise ValueError(f"Incomplete rows: {path}")
    for row, info, mask in zip(rows, infos, masks):
        if row["name"] != info["name"] or row["index"] != info["index"]:
            raise ValueError("CSV row order differs")
        validate_prediction(mask)
    if digest_json(summarize(rows)) != digest_json(record["summary"]):
        raise ValueError(f"CSV summary mismatch: {path}")
    return record, rows, masks


def read_gt(data, infos):
    labels = []
    for info in infos:
        path = Path(info["paths"]["label"]) if "paths" in info else data / "test/label" / info["name"]
        if sha256_file(path) != info["sha256"]["label"]:
            raise ValueError(f"Changed label: {path}")
        with Image.open(path) as image:
            labels.append(np.asarray(image)[:, :, 0].copy())
    return np.stack(labels)


def verify_confusions(rows, masks, labels):
    for row, mask, label in zip(rows, masks, labels):
        observed = counts(mask, label == 255)
        if any(observed[key] != row[key] for key in observed):
            raise ValueError(f"Mask/label/CSV counts disagree: {row['name']}")


def pair_diagnostics(a_name, b_name, a, b, gt, rows_a, rows_b):
    total = dict(disagreement_pixels=0, shared_fn_pixels=0, shared_fp_pixels=0,
                 b_corrects_a_fn_pixels=0, b_adds_fp_pixels=0,
                 a_corrects_b_fn_pixels=0, a_adds_fp_pixels=0)
    or_rows, and_rows = [], []
    disagreement_by_image = []
    for pa, pb, truth in zip(a, b, gt):
        total["disagreement_pixels"] += int(np.count_nonzero(pa ^ pb))
        disagreement_by_image.append(int(np.count_nonzero(pa ^ pb)))
        total["shared_fn_pixels"] += int(np.count_nonzero(truth & ~pa & ~pb))
        total["shared_fp_pixels"] += int(np.count_nonzero(~truth & pa & pb))
        total["b_corrects_a_fn_pixels"] += int(np.count_nonzero(truth & ~pa & pb))
        total["b_adds_fp_pixels"] += int(np.count_nonzero(~truth & ~pa & pb))
        total["a_corrects_b_fn_pixels"] += int(np.count_nonzero(truth & pa & ~pb))
        total["a_adds_fp_pixels"] += int(np.count_nonzero(~truth & pa & ~pb))
        or_rows.append(counts(pa | pb, truth))
        and_rows.append(counts(pa & pb, truth))
    positive = [(ra["iou"], rb["iou"]) for ra, rb in zip(rows_a, rows_b) if ra["building_pixels"] > 0]
    negative = [(ra["fp"], rb["fp"]) for ra, rb in zip(rows_a, rows_b) if ra["building_pixels"] == 0]
    result = dict(a=a_name, b=b_name, **total,
                  positive_image_iou_wins={a_name: sum(va > vb for va, vb in positive),
                                           b_name: sum(vb > va for va, vb in positive),
                                           "ties": sum(va == vb for va, vb in positive)},
                  negative_image_fewer_fp_wins={a_name: sum(va < vb for va, vb in negative),
                                               b_name: sum(vb < va for va, vb in negative),
                                               "ties": sum(va == vb for va, vb in negative)},
                  fixed_union_diagnostic=aggregate(or_rows), fixed_intersection_diagnostic=aggregate(and_rows),
                  interpretation="Offline descriptive comparison only; OR/AND run both models and require summed cost. No learned or Agent policy evaluated.")
    return result, disagreement_by_image


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def table(headers, rows):
    esc = lambda value: html.escape(str(value))
    return "<div class='scroll'><table><thead><tr>" + "".join(f"<th>{esc(h)}</th>" for h in headers) + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in row) + "</tr>" for row in rows) + "</tbody></table></div>"


def render_charts(out, clean, stress):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [LABELS[name] for name in MODEL_NAMES]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 160})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), constrained_layout=True)
    plots = [("Foreground building IoU", "IoU (%)", [100 * c["iou"] for c in clean]),
             ("Warmed detection pipeline", "Mean latency (ms / pair)", [c["mean_ms"] for c in clean]),
             ("Peak Torch GPU allocation", "Peak allocated (MiB)", [c["peak_allocated_mib"] for c in clean])]
    for ax, (title, ylabel, values) in zip(axes, plots):
        bars = ax.bar(names, values, color="#315b78", width=.6)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("Model (LEVIR checkpoint)")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=18)
        ax.set_ylim(0, max(values) * 1.2)
        for bar, value in zip(bars, values):
            ax.annotate(f"{value:.2f}", (bar.get_x() + bar.get_width()/2, bar.get_height()),
                        ha="center", va="bottom", xytext=(0, 3), textcoords="offset points", fontsize=9)
    fig.suptitle("Accuracy / memory: 1,929 pairs; latency: fresh matched60 audit · batch1 FP32 · RTX 4060 Laptop", fontsize=10)
    fig.savefig(out / "clean_comparison.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), constrained_layout=True)
    for ax, transform in zip(axes, ("shift_4_4", "blur_1_5", "noise_10")):
        selected = [row for row in stress if row["transform"] == transform]
        ax.bar(names, [100 * row["clean_matched_iou"] for row in selected], width=.62, label="Clean matched60", color="#ced8df")
        ax.bar(names, [100 * row["iou"] for row in selected], width=.34, label=transform, color="#315b78")
        ax.set_title(transform + " · B only", loc="left", fontsize=11)
        ax.set_xlabel("Model (LEVIR checkpoint)")
        ax.set_ylabel("Foreground building IoU (%)")
        ax.set_ylim(0, 100)
        ax.tick_params(axis="x", rotation=18)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Controlled observation stress · same 60 pairs per transform · descriptive subset only", fontsize=11)
    fig.savefig(out / "stress_comparison.png")
    plt.close(fig)


def montage(out, data, infos, labels, predictions, rows, disagreements):
    from PIL import ImageDraw, ImageFont
    best = max(MODEL_NAMES, key=lambda model: aggregate(rows[model])["iou"])
    positives = [i for i, item in enumerate(infos) if item["building_pixels"]]
    median_score = np.median([rows[best][i]["iou"] for i in positives])
    picks = [("Best model: median positive IoU", min(positives, key=lambda i: (abs(rows[best][i]["iou"] - median_score), i))),
             ("Best model: lowest positive IoU", min(positives, key=lambda i: (rows[best][i]["iou"], i))),
             ("Largest model disagreement", max(range(len(infos)), key=lambda i: (disagreements[i], -i))),
             ("Best model: largest negative FP", max((i for i, item in enumerate(infos) if not item["building_pixels"]), key=lambda i: (rows[best][i]["fp"], -i)))]
    width, row_h = 7 * 256, 292
    board = Image.new("RGB", (width, 48 + row_h * len(picks)), "white")
    draw = ImageDraw.Draw(board)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 16)
    small = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 13)
    for col, name in enumerate(["A (before)", "B (after)", "GT: building / road"] + [LABELS[m] for m in MODEL_NAMES]):
        draw.text((col * 256 + 8, 12), name, fill="black", font=font)
    selected_cases = []
    for row_number, (reason, index) in enumerate(picks):
        info, truth = infos[index], labels[index] == 255
        y = 48 + row_number * row_h
        for col, kind in enumerate(("A", "B")):
            with Image.open(data / "test" / kind / info["name"]) as img:
                board.paste(img, (col * 256, y))
        gt_rgb = np.zeros((256, 256, 3), np.uint8)
        gt_rgb[truth] = 255
        gt_rgb[labels[index] == 128] = 128
        board.paste(Image.fromarray(gt_rgb), (512, y))
        for col, model in enumerate(MODEL_NAMES, start=3):
            pred = predictions[model][index]
            overlay = np.zeros((256, 256, 3), np.uint8)
            overlay[pred & truth] = (34, 160, 90)
            overlay[pred & ~truth] = (220, 55, 55)
            overlay[~pred & truth] = (60, 110, 230)
            board.paste(Image.fromarray(overlay), (col * 256, y))
            draw.text((col * 256 + 5, y + 260), f"IoU={fmt(rows[model][index]['iou'], 3)} FP={rows[model][index]['fp']}", fill="black", font=small)
        draw.text((8, y + 260), info["name"] + " | " + reason, fill="black", font=small)
        selected_cases.append(dict(name=info["name"], reason=reason, reference_model=best))
    board.save(out / "cases.png")
    return selected_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "work/model-suitability-eval-20261122")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/model-suitability-20261122")
    args = parser.parse_args()
    base, out = args.base.resolve(), args.output.resolve()
    protocol = read_json(base / "prepared/protocol.json")
    manifest = read_json(base / "prepared/manifest.json")
    stress_manifest = read_json(base / "prepared/stress_manifest.json")
    infos, stress_infos = manifest["images"], stress_manifest["images"]
    data = Path(manifest["data_root"])
    clean_labels, stress_labels = read_gt(data, infos), read_gt(data, stress_infos)
    gt = clean_labels == 255
    clean_records, all_rows, all_masks, clean, stress = {}, {}, {}, [], []
    selected = set(protocol["suites"]["stress"]["clean_reference_names"])
    for model in MODEL_NAMES:
        record, rows, masks = verified_result(base, "clean", model, protocol, infos)
        verify_confusions(rows, masks, clean_labels)
        clean_records[model], all_rows[model], all_masks[model] = record, rows, masks
        summary = record["summary"]
        cost = read_json(base / "benchmark" / (model + ".json"))
        if (cost["protocol_sha256"] != digest_json(protocol) or cost["accuracy_identity_sha256"] != digest_json(record["identity"])
                or cost["pairs"] != 60 or not cost["all_masks_equal_full_pass"]):
            raise ValueError("Cost audit identity/count/prediction mismatch: " + model)
        clean.append(dict(model=model, **{key: summary[key] for key in ("image_count", "tp", "fp", "fn", "tn", "iou", "f1", "precision", "recall")},
                          mean_ms=cost["mean_ms"], median_ms=cost["median_ms"], p95_ms=cost["p95_ms"],
                          cost_pairs=60, cost_basis="fresh matched60 serial audit; unfiltered",
                          full_pass_mean_ms=summary["timing"]["mean_inference_pipeline_ms"],
                          full_pass_median_ms=summary["timing"]["median_inference_pipeline_ms"],
                          full_pass_p95_ms=summary["timing"]["p95_inference_pipeline_ms"],
                          full_pass_max_ms=1000*max(row["elapsed_seconds"] for row in rows),
                          peak_allocated_mib=record["peak_allocated_gpu_mib"], peak_reserved_mib=record["peak_reserved_gpu_mib"],
                          no_building_any_fp_images=summary["no_building"]["images_with_any_prediction"],
                          no_building_images=summary["no_building"]["image_count"],
                          no_building_fp_pixel_rate=summary["no_building"]["false_positive_pixel_rate"]))
        stress_record, stress_rows, stress_masks = verified_result(base, "stress", model, protocol, stress_infos)
        verify_confusions(stress_rows, stress_masks, stress_labels)
        matched = aggregate([row for row in rows if row["name"] in selected])
        for transform, summary in stress_record["summary"]["transforms"].items():
            stress.append(dict(model=model, transform=transform, image_count=summary["image_count"],
                               clean_matched_iou=matched["iou"], clean_matched_f1=matched["f1"],
                               iou=summary["iou"], f1=summary["f1"], precision=summary["precision"], recall=summary["recall"],
                               iou_delta_pp=100 * (summary["iou"] - matched["iou"]),
                               no_building_any_fp_images=summary["no_building"]["images_with_any_prediction"],
                               no_building_fp_pixel_rate=summary["no_building"]["false_positive_pixel_rate"]))
        print("VERIFIED " + model, flush=True)
    pairs, disagreements = [], np.zeros(len(infos), np.int64)
    for a, b in itertools.combinations(MODEL_NAMES, 2):
        pair, by_image = pair_diagnostics(a, b, all_masks[a], all_masks[b], gt, all_rows[a], all_rows[b])
        pairs.append(pair)
        disagreements += np.asarray(by_image)
    oracle_rows = []
    selections = {model: 0 for model in MODEL_NAMES}
    for index, info in enumerate(infos):
        if info["building_pixels"]:
            chosen = max(MODEL_NAMES, key=lambda model: all_rows[model][index]["iou"])
        else:
            chosen = min(MODEL_NAMES, key=lambda model: all_rows[model][index]["fp"])
        oracle_rows.append(all_rows[chosen][index])
        selections[chosen] += 1
    out.mkdir(parents=True, exist_ok=True)
    blur_audit = read_json(base / "ddpm_blur_repeat_audit.json")
    if (blur_audit["full_decoder_feature_vs_pruned_logits_max_abs_diff"] != 0
            or not all(row["clean_repeated_mask_equal"] and row["blur_repeated_mask_equal"] for row in blur_audit["repeated_cases"])):
        raise ValueError("DDPM blur sensitivity audit did not pass")
    shutil.copy2(base / "ddpm_blur_repeat_audit.png", out / "ddpm_blur_repeat_audit.png")
    write_json(out / "ddpm_blur_repeat_audit.json", blur_audit)
    shutil.copy2(ROOT / "evaluation/model_sources.json", out / "model_sources.json")
    render_charts(out, clean, stress)
    cases = montage(out, data, infos, clean_labels, all_masks, all_rows, disagreements)
    results = dict(created_utc=datetime.now(timezone.utc).isoformat(), protocol_sha256=digest_json(protocol),
                   clean=clean, stress=stress, pair_diagnostics=pairs,
                   offline_per_image_oracle=dict(summary=aggregate(oracle_rows), selections=selections,
                       interpretation="Select maximal image IoU on building-positive tiles, minimal FP on negatives, ties fixed MODEL_NAMES order. Uses GT: diagnostic only, not a global micro-IoU upper bound or deployable Agent."),
                   selected_cases=cases, limitations=protocol["limits"], raw_result_base=str(base),
                   ddpm_blur_repeat_audit=blur_audit)
    ranking = sorted(clean, key=lambda row: row["iou"], reverse=True)
    fastest = min(clean, key=lambda row: row["mean_ms"])
    fewest_alarms = min(clean, key=lambda row: row["no_building_any_fp_images"])
    leaders = {transform: max((row for row in stress if row["transform"] == transform), key=lambda row: row["iou"])
               for transform in ("shift_4_4", "blur_1_5", "noise_10")}
    results["observations"] = {
        "clean_iou_ranking": [row["model"] for row in ranking],
        "leader_margin_over_second_pp": 100*(ranking[0]["iou"]-ranking[1]["iou"]),
        "fastest_measured_pipeline": fastest["model"],
        "fewest_negative_images_with_any_fp": fewest_alarms["model"],
        "stress_iou_leaders": {name: row["model"] for name, row in leaders.items()},
        "interpretation": "Point estimates for these fixed pretrained profiles and tiles. Close scores are not evidence of statistical significance or universal model superiority. No deployment policy chosen or tuned."}
    write_json(out / "results.json", results)
    write_csv(out / "clean_summary.csv", clean)
    write_csv(out / "stress_summary.csv", stress)
    sections = ["<h1>四模型建筑变化场景适用性评估</h1>",
                "<p>DDPM-CD、ChangeFormer、BIT、TinyCD · LEVIR-MCI 官方测试列表 1,929 对 · 2026-11-22—23</p>",
                "<p class='notice'>本报告判断已接入模型在当前建筑变化任务中的适用性。LEVIR-CD 训练与 LEVIR-MCI 地理或样本重叠未排除；这不是独立域外泛化、论文原始指标复现或 Agent 调度收益实验。</p>",
                "<h2>本轮适用性判断</h2>",
                f"<p>在本批1,929对建筑变化图像上，{LABELS[ranking[0]['model']]} 的IoU点估计最高（{fmt(100*ranking[0]['iou'])}%），比第二名 {LABELS[ranking[1]['model']]} 高 {fmt(100*(ranking[0]['iou']-ranking[1]['iou']))} 个百分点；差距很小，不能据此声称统计显著或普遍优于其他模型。四个模型都已获得真实权重、全量预测与标注对照证据，结论针对这些权重和部署设置。</p>",
                f"<p>连续60对短测中，{LABELS[fastest['model']]} 平均detect耗时最低（{fmt(fastest['mean_ms'])} ms/对）；建筑负样本任意误报图数最少的是 {LABELS[fewest_alarms['model']]}（{fewest_alarms['no_building_any_fp_images']}/1051）。两项可分别作为首检成本和误报风险的能力画像证据。</p>",
                "<p>固定压力子集中，各变换受扰IoU最高的模型分别为：" + "；".join(f"{name}：{LABELS[row['model']]}（{fmt(row['iou']*100)}%）" for name, row in leaders.items()) + "。这些结果用于发现复核候选条件；尚未证明部署时可由可观测质量特征识别胜者。</p>",
                "<p>系统下一步应保留精度、成本及互补性证据，先在独立开发集设计可观测触发条件，再用独立保留集比较固定流程、规则调度和Agent。每次额外调用都计入成本；不因工具数量增加就宣称Agent必要，也不根据本测试集标签反向挑选部署策略。</p>",
                "<h2>完整测试集结果</h2>",
                table(["模型", "IoU %", "F1 %", "Precision %", "Recall %", "均时 ms", "P95 ms", "峰值 allocated MiB", "峰值 reserved MiB"],
                      [[LABELS[r["model"]]] + [fmt(r[k]*100) for k in ("iou", "f1", "precision", "recall")] + [fmt(r[k]) for k in ("mean_ms", "p95_ms", "peak_allocated_mib", "peak_reserved_mib")] for r in clean]),
                "<img src='clean_comparison.png' alt='四模型精度和成本对比'>",
                "<p>指标先累计全量像素 TP/FP/FN/TN，再计算建筑前景 IoU/F1。标签首通道255=建筑，128=道路、0=背景均为建筑任务负类。不是逐图平均IoU或MIoU。每模型官方LEVIR权重、原生256、batch1 FP32、2 CPU线程、三次预热、无增强/调阈值。显存为全量测试PyTorch峰值，包含模型驻留，不是nvidia-smi总显存。</p>",
                "<p>成本单独使用连续串行的相同60张原图短测，三次预热后各单轮，不删除离群点；预测与全量测试逐像素一致。计时包含现有detect的读图、预处理、推理和返回CPU mask，GPU前后同步；排除模型加载、标签、指标、落盘及LLM。DDPM完整测试的一张出现2661.44秒异常等待，因此不把其全量均值作为常态速度比较。所有原始时长均保留在CSV及JSON。</p>",
                table(["模型", "完整集均时 ms（含中断）", "完整集中位 ms", "完整集P95 ms", "最长单对 ms"],
                      [[LABELS[r["model"]]] + [fmt(r[k]) for k in ("full_pass_mean_ms", "full_pass_median_ms", "full_pass_p95_ms", "full_pass_max_ms")] for r in clean]),
                "<h2>建筑负样本误报</h2>",
                table(["模型", "任意误报图数 / 1051", "建筑负样本FP像素率 %", "无标注变化任意FP图 / 953", "仅道路任意FP图 / 98"],
                      [[LABELS[r["model"]], str(r["no_building_any_fp_images"]) + " / 1051", fmt(100*r["no_building_fp_pixel_rate"]),
                        clean_records[r["model"]]["summary"]["groups"]["no_annotated_change"]["negative_diagnostics"]["images_with_any_prediction"],
                        clean_records[r["model"]]["summary"]["groups"]["road_only"]["negative_diagnostics"]["images_with_any_prediction"]] for r in clean]),
                "<p>任意FP图：只要出现1个预测建筑正像素即计入，不是业务报警阈值。负样本指没有标注建筑变化，可能存在未标注变化。878张建筑正样本、953张无标注变化、98张仅道路；完整分组和建筑面积档位结果见原始metrics.json。</p>",
                "<h2>固定受控扰动</h2>",
                "<p>按官方列表每组取前20张，共60张；每张仅改变B，分别向右/下平移4像素（边缘复制）、高斯模糊radius1.5、RGB高斯噪声σ10。A与原场景GT保持不变。每个变换均与同样60张原图比较，共180次新增推理/模型。非随机代表性抽样，不外推总体鲁棒性。</p>",
                table(["模型", "扰动", "同60张原图 IoU %", "受扰 IoU %", "差值 pp", "受扰F1 %"],
                      [[LABELS[r["model"]], r["transform"], fmt(100*r["clean_matched_iou"]), fmt(100*r["iou"]), fmt(r["iou_delta_pp"]), fmt(100*r["f1"])] for r in stress]),
                "<img src='stress_comparison.png' alt='固定60张受扰动与原图对比'>",
                "<h2>DDPM-CD 模糊敏感性独立复核</h2><p>固定压力子集中的前3张建筑正样本已重新运行原图和模糊图；两种预测均与完整测试逐像素一致。第一张模糊图还比较了保留全部官方decoder特征与裁剪未用特征的适配器，logits最大绝对差为0。因此，本次模糊退化有重复证据支持，不能因为模型名称含扩散或去噪就预设其抗模糊。该结果仅针对这套权重、原生256部署与固定变换，不推广到所有扩散模型。</p>",
                "<img src='ddpm_blur_repeat_audit.png' alt='三张固定样本原图与模糊输入重复推理'>",
                "<h2>模型互补性诊断</h2>",
                table(["A", "B", "B纠正A漏检像素", "B新增FP像素", "A纠正B漏检像素", "A新增FP像素", "OR IoU %", "AND IoU %"],
                      [[LABELS[p["a"]], LABELS[p["b"]], p["b_corrects_a_fn_pixels"], p["b_adds_fp_pixels"], p["a_corrects_b_fn_pixels"], p["a_adds_fp_pixels"], fmt(100*p["fixed_union_diagnostic"]["iou"]), fmt(100*p["fixed_intersection_diagnostic"]["iou"])] for p in pairs]),
                "<p>OR/AND为事后固定融合诊断，两模型都必须运行，成本相加；没有据此在同一测试集选择部署策略。results.json另存逐图GT择优oracle诊断（不是全局micro-IoU最优上界），不能当作Agent实际收益。真正的选择策略必须在独立开发集设计/冻结，并在独立保留集执行和评估。</p>",
                "<h2>可复查案例</h2><p>根据全部结果按预定义规则选取：最佳模型正样本IoU中位、最差正样本、最大模型分歧、最佳模型最严重负样本误报。选择规则与文件名保存在results.json。模型图：绿=TP，红=FP，蓝=FN，黑=TN；GT白=建筑变化，灰=道路变化。</p>",
                "<img src='cases.png' alt='原图、GT与各模型误差图'>",
                "<h2>证据与复跑</h2><p>下载 <a href='clean_summary.csv'>完整集汇总CSV</a> · <a href='stress_summary.csv'>扰动汇总CSV</a> · <a href='results.json'>全部诊断JSON</a> · <a href='model_sources.json'>模型来源与真实权重哈希</a> · <a href='evidence.zip'>结果证据包</a>。每模型原始CSV/NPZ、协议、代码和权重哈希、运行环境、加载耗时、会话记录与断点位于 <code>" + html.escape(str(base)) + "</code>。复跑入口：<code>python -B -m evaluation.run_all</code>；随后执行<code>evaluation.benchmark</code>、<code>evaluation.audit_ddpm_blur</code>和<code>evaluation.analyze</code>模块。源码说明在仓库evaluation目录。证据包不含数据集、模型权重和密钥。</p>"]
    page = "<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>四模型场景适用性评估</title><style>body{font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif;color:#202830;background:#fff;margin:auto;max-width:1200px;padding:32px}h1{font-size:28px}h2{font-size:21px;margin-top:40px}p{max-width:1100px}.notice{background:#f1f4f6;padding:16px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px;text-align:right;border-bottom:1px solid #d9dfe3;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#f4f6f7}img{max-width:100%;height:auto;margin:18px 0}a{color:#235d80}code{overflow-wrap:anywhere;font-size:13px}</style>" + "".join(sections) + "</html>"
    (out / "report.html").write_text(page, encoding="utf-8")
    with zipfile.ZipFile(out / "evidence.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in out.iterdir():
            if path.is_file() and path.suffix in {".html", ".json", ".csv", ".png"}:
                archive.write(path, "report/" + path.name)
        for suite, model in itertools.product(("clean", "stress"), MODEL_NAMES):
            for name in ("identity.json", "protocol.json", "metrics.json", "per_image.csv", "predictions.npz", "sessions.json"):
                archive.write(base / suite / model / name, f"raw/{suite}/{model}/{name}")
        for path in (base / "prepared").glob("*.json"):
            archive.write(path, "prepared/" + path.name)
        for path in (base / "benchmark").glob("*.json"):
            archive.write(path, "benchmark/" + path.name)
        for path in (ROOT / "evaluation").iterdir():
            if path.is_file() and path.suffix in {".py", ".json", ".md"}:
                archive.write(path, "evaluation/" + path.name)
    print("REPORT " + str(out / "report.html"), flush=True)


if __name__ == "__main__":
    main()
