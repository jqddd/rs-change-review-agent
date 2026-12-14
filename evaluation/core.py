"""CPU-only metrics, provenance and resumable prediction chunks."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_TEST_LIST_SHA256 = "ddcb0ad75067ce14f67d162ba2631cba98a1ddf38b78b5fb7f27cbb1183e4877"
EXPECTED_GROUPS = {"building_positive": 878, "no_annotated_change": 953, "road_only": 98}
IMAGE_SHAPE = (256, 256)
MODEL_NAMES = ("ddpm_cd", "changeformer", "bit", "tinycd")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def validate_prediction(prediction, shape=IMAGE_SHAPE):
    """Reject probabilities/nonfinite/nonbinary data before any boolean cast."""
    array = np.asarray(prediction)
    if array.shape != tuple(shape):
        raise ValueError(f"Prediction shape {array.shape}, expected {tuple(shape)}")
    if array.dtype.kind not in "buif" or not np.isfinite(array).all():
        raise ValueError("Prediction must contain finite numeric binary values")
    if not np.isin(array, (0, 1)).all():
        raise ValueError("Prediction must be binary {0,1}; probabilities are not masks")
    return array.astype(bool, copy=False)


def label_masks(labels, shape=IMAGE_SHAPE):
    array = np.asarray(labels)
    if array.shape != tuple(shape) or not np.isin(array, (0, 128, 255)).all():
        raise ValueError("Expected 2D first-channel labels in {0,128,255}")
    return array == 255, array == 128


def counts(pred, gt):
    pred, gt = np.asarray(pred, bool), np.asarray(gt, bool)
    if pred.shape != gt.shape:
        raise ValueError("Prediction/GT shape mismatch; broadcasting is forbidden")
    return {"tp": int(np.count_nonzero(pred & gt)), "fp": int(np.count_nonzero(pred & ~gt)),
            "fn": int(np.count_nonzero(~pred & gt)), "tn": int(np.count_nonzero(~pred & ~gt))}


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def metrics(confusion):
    tp, fp, fn, tn = (confusion[key] for key in ("tp", "fp", "fn", "tn"))
    return dict(confusion, iou=ratio(tp, tp + fp + fn), f1=ratio(2 * tp, 2 * tp + fp + fn),
                precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                specificity=ratio(tn, tn + fp), pixel_accuracy=ratio(tp + tn, tp + fp + fn + tn))


def semantic_metrics(matrix, classes):
    """Summarize a confusion matrix whose rows are truth and columns prediction."""
    matrix = np.asarray(matrix, dtype=np.int64)
    if matrix.shape != (len(classes), len(classes)):
        raise ValueError("Confusion matrix must have one row and column per class")
    valid_pixels = int(matrix.sum())
    per_class = {}
    for index, label in enumerate(classes):
        tp = int(matrix[index, index])
        fp = int(matrix[:, index].sum()) - tp
        fn = int(matrix[index, :].sum()) - tp
        per_class[str(label)] = metrics({"tp": tp, "fp": fp, "fn": fn, "tn": valid_pixels - tp - fp - fn})
    macro = {}
    for metric in ("iou", "f1"):
        observed = [row[metric] for row in per_class.values() if row[metric] is not None]
        macro[metric] = float(np.mean(observed)) if observed else None
    return {"class_ids": list(classes), "confusion_gt_rows": matrix.tolist(), "metrics_per_class": per_class,
            "miou": macro["iou"], "macro_f1": macro["f1"], "valid_pixels": valid_pixels}


def aggregate(rows, prefix=""):
    return dict(image_count=len(rows), **metrics({key: sum(row[prefix + key] for row in rows)
                                                for key in ("tp", "fp", "fn", "tn")}))


def size_group(building_pixels):
    fraction = building_pixels / (IMAGE_SHAPE[0] * IMAGE_SHAPE[1])
    return ("none" if not building_pixels else "small_le_1pct" if fraction <= .01
            else "medium_le_5pct" if fraction <= .05 else "large_gt_5pct")


def score_prediction(prediction, labels, info, elapsed_seconds):
    pred = validate_prediction(prediction)
    gt, road = label_masks(labels)
    row = {key: info[key] for key in ("index", "name", "group", "building_pixels", "road_pixels", "building_size_group")}
    for key in ("source_name", "transform"):
        if key in info:
            row[key] = info[key]
    if int(gt.sum()) != info["building_pixels"] or int(road.sum()) != info["road_pixels"]:
        raise ValueError("Label counts differ from prepared manifest")
    row.update(metrics(counts(pred, gt)))
    row.update({"any_" + key: value for key, value in counts(pred, gt | road).items()})
    row.update(predicted_pixels=int(pred.sum()), road_fp_pixels=int(np.count_nonzero(pred & road)),
               background_fp_pixels=int(np.count_nonzero(pred & ~(gt | road))), elapsed_seconds=float(elapsed_seconds))
    return row


def negative_diagnostics(rows):
    negative = [row for row in rows if row["building_pixels"] == 0]
    values = np.asarray([row["fp"] for row in negative], dtype=np.float64)
    return {"image_count": len(negative), "images_with_any_prediction": sum(row["fp"] > 0 for row in negative),
            "fraction_images_with_any_prediction": ratio(sum(row["fp"] > 0 for row in negative), len(negative)),
            "mean_false_positive_pixels": float(values.mean()) if len(values) else None,
            "median_false_positive_pixels": float(np.median(values)) if len(values) else None,
            "p95_false_positive_pixels": float(np.percentile(values, 95)) if len(values) else None,
            "false_positive_pixel_rate": ratio(sum(row["fp"] for row in negative), len(negative) * 256 * 256)}


def summarize(rows):
    summary = aggregate(rows)
    summary["groups"] = {}
    for group in EXPECTED_GROUPS:
        selected = [row for row in rows if row["group"] == group]
        summary["groups"][group] = aggregate(selected)
        if group != "building_positive":
            summary["groups"][group]["negative_diagnostics"] = negative_diagnostics(selected)
    summary["building_size_groups"] = {group: aggregate([row for row in rows if row["building_size_group"] == group])
                                        for group in ("small_le_1pct", "medium_le_5pct", "large_gt_5pct")}
    summary["no_building"] = negative_diagnostics(rows)
    summary["road_false_positive_pixels"] = sum(row["road_fp_pixels"] for row in rows)
    summary["road_false_positive_pixel_rate"] = ratio(summary["road_false_positive_pixels"], sum(row["road_pixels"] for row in rows))
    summary["background_false_positive_pixels"] = sum(row["background_fp_pixels"] for row in rows)
    summary["all_annotated_change_diagnostic"] = aggregate(rows, "any_")
    if rows and "transform" in rows[0]:
        summary["transforms"] = {name: summarize([{key: value for key, value in row.items() if key != "transform"}
                                                   for row in rows if row["transform"] == name])
                                  for name in sorted({row["transform"] for row in rows})}
    times = np.asarray([row["elapsed_seconds"] for row in rows], np.float64)
    summary["timing"] = {"pairs": len(rows), "total_pipeline_seconds": float(times.sum()),
                         "mean_inference_pipeline_ms": float(times.mean() * 1000) if len(times) else None,
                         "median_inference_pipeline_ms": float(np.median(times) * 1000) if len(times) else None,
                         "p95_inference_pipeline_ms": float(np.percentile(times, 95) * 1000) if len(times) else None}
    return summary


def save_chunk(directory, identity_hash, rows, masks):
    """JSON is the commit marker. An orphan NPZ after interruption is ignored."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    start, stop = rows[0]["index"], rows[-1]["index"] + 1
    if [row["index"] for row in rows] != list(range(start, stop)):
        raise ValueError("Chunk indices must be contiguous")
    arrays = np.stack([validate_prediction(mask) for mask in masks])
    if len(arrays) != len(rows):
        raise ValueError("Chunk mask/row count mismatch")
    target = directory / f"chunk_{start:06d}_{stop:06d}.npz"
    temp = target.with_suffix(".npz.tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, masks=arrays, names=np.asarray([row["name"] for row in rows]))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, target)
    metadata = {"identity_hash": identity_hash, "start": start, "stop": stop,
                "npz_sha256": sha256_file(target), "rows": rows}
    write_json(target.with_suffix(".json"), dict(metadata, metadata_sha256=digest_json(metadata)))


def load_chunks(directory, identity_hash, infos):
    """Reject gaps, changed identities, corrupt arrays and changed row ordering."""
    rows, masks = [], []
    for path in sorted(Path(directory).glob("chunk_*.json")):
        meta = read_json(path)
        metadata_hash = meta.pop("metadata_sha256", None)
        if metadata_hash != digest_json(meta):
            raise ValueError(f"Chunk metadata SHA256 mismatch: {path}")
        if meta.get("identity_hash") != identity_hash:
            raise ValueError(f"Resume identity mismatch: {path}")
        start, stop = meta["start"], meta["stop"]
        if start != len(rows) or not start < stop <= len(infos):
            raise ValueError(f"Noncontiguous/overlapping chunk: {path}")
        expected = [item["name"] for item in infos[start:stop]]
        chunk_rows = meta["rows"]
        if [row["name"] for row in chunk_rows] != expected or [row["index"] for row in chunk_rows] != list(range(start, stop)):
            raise ValueError(f"Chunk row/list mismatch: {path}")
        array_path = path.with_suffix(".npz")
        if sha256_file(array_path) != meta["npz_sha256"]:
            raise ValueError(f"Chunk SHA256 mismatch: {array_path}")
        with np.load(array_path, allow_pickle=False) as saved:
            if saved["names"].tolist() != expected or saved["masks"].shape != (stop - start, *IMAGE_SHAPE):
                raise ValueError(f"Chunk names/shape mismatch: {path}")
            chunk_masks = saved["masks"].copy()
        for row, mask in zip(chunk_rows, chunk_masks):
            validate_prediction(mask)
            if row["predicted_pixels"] != int(mask.sum()) or sum(row[key] for key in ("tp", "fp", "fn", "tn")) != 256 * 256:
                raise ValueError(f"Chunk counts/mask mismatch: {path}")
            if not np.isfinite(row["elapsed_seconds"]) or row["elapsed_seconds"] < 0:
                raise ValueError(f"Invalid saved timing: {path}")
        rows.extend(chunk_rows)
        masks.extend(chunk_masks)
    return rows, masks


def assert_identity(saved, current):
    if digest_json(saved) != digest_json(current):
        changed = sorted(key for key in set(saved) | set(current) if saved.get(key) != current.get(key))
        raise ValueError("Resume identity mismatch in: " + ", ".join(changed))


def finalize(output, identity, protocol, rows, masks, sessions):
    output = Path(output)
    if len(rows) != protocol["suites"][identity["suite"]]["pairs"]:
        raise ValueError("Refusing to mark a partial evaluation complete")
    with (output / "per_image.csv.tmp").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(output / "per_image.csv.tmp", output / "per_image.csv")
    with (output / "predictions.npz.tmp").open("wb") as stream:
        np.savez_compressed(stream, masks=np.stack(masks), names=np.asarray([row["name"] for row in rows]),
                            protocol_sha256=np.asarray(digest_json(protocol)), identity_sha256=np.asarray(digest_json(identity)))
    os.replace(output / "predictions.npz.tmp", output / "predictions.npz")
    result = {"status": "COMPLETE", "identity": identity, "protocol": protocol, "summary": summarize(rows),
              "sessions": sessions,
              "peak_allocated_gpu_mib": max((session.get("peak_allocated_gpu_mib", 0) for session in sessions), default=0),
              "peak_reserved_gpu_mib": max((session.get("peak_reserved_gpu_mib", 0) for session in sessions), default=0),
              "predictions_sha256": sha256_file(output / "predictions.npz"),
              "per_image_sha256": sha256_file(output / "per_image.csv")}
    write_json(output / "metrics.json", result)
    return result
