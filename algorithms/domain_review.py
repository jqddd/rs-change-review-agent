"""Image profiling and label-aware evaluation for the domain review workflow."""
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling

from algorithms.registration.inference import AlignmentInspector
from algorithms.registration.feature_translation import inspect_feature_translation
from algorithms.registration.structural import gray, inspect as inspect_geometry
from algorithms.registration.target import load_rgb
from evaluation.core import counts, metrics, semantic_metrics, sha256_file

FEATURES = ("brightness", "contrast", "entropy", "texture")


def local_path(value):
    path = Path(value)
    if not path.is_absolute() or not path.is_file():
        raise ValueError("Expected an existing absolute local file path")
    return path.resolve()


def histogram_features(gray):
    hist = np.bincount(gray.ravel(), minlength=256) / gray.size
    nonzero = hist[hist > 0]
    return dict(brightness=float(gray.mean() / 255), contrast=float(gray.std() / 255),
                entropy=float(-(nonzero * np.log2(nonzero)).sum() / 8),
                texture=float(np.abs(np.diff(gray.astype(float), axis=1)).mean() / 255)
                if gray.shape[1] > 1 else 0.0)


def describe(path):
    path = local_path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        with rasterio.open(path) as source:
            if source.count > 512:
                raise ValueError("Maximum supported band count is 512")
            # These are sampled statistics, not a full-resolution valid-area mask.
            factor = max(1, source.width / 256, source.height / 256)
            a = source.read(out_shape=(source.count, max(1, round(source.height / factor)),
                                       max(1, round(source.width / factor))),
                            masked=True, resampling=Resampling.nearest)
            bands = [band.compressed() for band in a]
            statistics = []
            for band in bands:
                band = band[np.isfinite(band)]
                if not band.size:
                    statistics.append(None)
                    continue
                hist, edges = np.histogram(band, bins=16)
                statistics.append(dict(mean=float(band.mean()), std=float(band.std()),
                                       histogram=hist.tolist(), edges=edges.tolist()))
            return dict(path=str(path), sha256=sha256_file(path), format=source.driver,
                        size=[source.width, source.height], dtype=list(source.dtypes),
                        channels=source.count, band_ids=list(source.descriptions),
                        crs=str(source.crs) if source.crs else None,
                        transform=list(source.transform)[:6] if source.crs else None,
                        pixel_size=list(source.res) if source.crs else None,
                        pixel_size_unit=source.crs.linear_units if source.crs and source.crs.is_projected
                        else "degree" if source.crs and source.crs.is_geographic else None,
                        bounds=list(source.bounds) if source.crs else None,
                        time=source.tags().get("TIFFTAG_DATETIME"),
                        invalid_sample_fraction=float(1 - ((~np.ma.getmaskarray(a))
                                                           & np.isfinite(a.data)).all(0).mean()),
                        statistics=statistics, sensor=None, cloud_fraction=None)
    with Image.open(path) as image:
        if image.format not in ("PNG", "JPEG") or image.width * image.height > 16_777_216:
            raise ValueError("Expected PNG/JPEG up to 16 megapixels, or a GeoTIFF")
        width, height = image.size
        array = np.asarray(image)
        profile = dict(path=str(path), sha256=sha256_file(path), format=image.format,
                       size=[width, height], dtype=str(array.dtype), mode=image.mode,
                       channels=len(image.getbands()), sensor=None, time=None, crs=None,
                       pixel_size=None, invalid_sample_fraction=None, cloud_fraction=None)
        if image.mode == "RGB":
            profile["band_ids"] = ["display_red", "display_green", "display_blue"]
            profile["statistics"] = [dict(mean=float(band.mean()), std=float(band.std()),
                                          histogram=np.bincount(band.ravel(), minlength=256)
                                          .reshape(16, 16).sum(1).tolist())
                                     for band in array.transpose(2, 0, 1)]
            profile["features"] = histogram_features(np.asarray(image.convert("L")))
        return profile


def profile_pair(before, after, check_alignment=True):
    a, b = describe(before), describe(after)
    rgb = (a.get("mode") == b.get("mode") == "RGB" and a["size"] == b["size"]
           and a["dtype"] == b["dtype"] == "uint8")
    alignment = {"status": "unknown", "method": "not_evaluated"}
    if check_alignment and rgb and a["size"] == [256, 256]:
        result = AlignmentInspector().inspect(a["path"], b["path"])
        alignment = {key: value for key, value in result.items() if key not in ("aligned_image", "valid_mask")}
        if alignment["status"] == "unknown":
            fallback = inspect_feature_translation(a["path"], b["path"])
            alignment = {**alignment, "feature_check": fallback}
            if fallback["status"] in {"misaligned", "refused"}:
                alignment.update(status=fallback["status"], reason=fallback["reason"], method=fallback["method"])
            if alignment["status"] == "unknown":
                # Re-measure the actual pixels. A window flag or user assertion
                # must never turn an inconclusive geometric result into success.
                try:
                    planes = [gray(load_rgb(Path(s["path"]), s["sha256"])[0]) for s in (a, b)]
                except ValueError:
                    alignment["structural_check"] = {"status": "unknown", "reason": "unsupported_rgb_grid"}
                else:
                    geometry = inspect_geometry(*planes)
                    details = {k: geometry[k] for k in ("status", "reason", "method", "alignment_verified")}
                    alignment["structural_check"] = dict(
                        details, landmarks=geometry["rigid"]["landmark_source"],
                        anchors=len(geometry["rigid"]["anchors"]),
                        phase_status=geometry["phase"]["status"], rigid_status=geometry["rigid"]["status"])
                    if geometry["status"] != "unknown":
                        alignment.update(details)
    grid_matches = None
    if a["crs"] and b["crs"]:
        grid_matches = a["crs"] == b["crs"] and a["size"] == b["size"] and a["transform"] == b["transform"]
    return {"before": a, "after": b, "compatible_rgb_pair": rgb, "alignment": alignment,
            "geospatial_grid_matches": grid_matches,
            "unknown_fields": [key for key in ("sensor", "time", "pixel_size", "cloud_fraction")
                               if a.get(key) is None or b.get(key) is None]}


def pair_features(profile):
    a, b = (profile[key].get("features") for key in ("before", "after"))
    if a is None or b is None:
        return None
    return np.array([(a[key] + b[key]) / 2 for key in FEATURES])


def match_datasets(profile, references, task_id, top_k=3):
    vector = pair_features(profile)
    candidates = []
    for ref in references:
        if task_id not in ref["task_ids"] or not profile["compatible_rgb_pair"] or vector is None:
            continue
        if profile["before"]["size"] != ref["size"] or len(ref["samples"]) < 3:
            continue
        samples = np.array([row["features"] for row in ref["samples"]])
        center, spread = np.median(samples, axis=0), np.maximum(samples.std(axis=0), .02)
        deviations = np.abs(vector - center) / spread
        candidates.append({"dataset_id": ref["dataset_id"], "distance": float(deviations.mean()),
                           "reference_samples": len(samples),
                           "feature_distances": dict(zip(FEATURES, deviations.tolist()))})
    candidates.sort(key=lambda row: (row["distance"], row["dataset_id"]))
    return {"candidates": candidates[:top_k], "missing_fields": profile["unknown_fields"],
            "score_kind": "descriptive_statistical_distance",
            "uncertainty": "limited_reference_coverage" if candidates else "no_compatible_reference"}


def label_data(path, allowed, ignore=None):
    path = local_path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        with rasterio.open(path) as ds:
            if ds.count != 1 or ds.width * ds.height > 16_777_216 or not ds.crs:
                raise ValueError("Expected one georeferenced label band up to 16 megapixels")
            data = ds.read(1, masked=True)
            grid = (str(ds.crs), tuple(ds.transform))
    else:
        with Image.open(path) as image:
            if image.width * image.height > 16_777_216 or image.format != "PNG":
                raise ValueError("Expected a PNG label mask up to 16 megapixels")
            data = np.ma.asarray(image)
        grid = None
        if data.ndim == 3 and data.shape[2] == 3 and np.array_equal(data[:, :, 0], data[:, :, 1]) and np.array_equal(data[:, :, 0], data[:, :, 2]):
            data = data[:, :, 0]
    if data.ndim != 2 or data.dtype.kind not in "biu":
        raise ValueError("Expected integer label mask with one unambiguous channel")
    valid = ~np.ma.getmaskarray(data)
    if ignore is not None:
        valid &= data.data != ignore
    if not np.isin(data.data[valid], allowed).all():
        raise ValueError("Unrecognized mask labels")
    return data.data, valid, grid


def read_mask(path, foreground=1, ignore=None, allowed=None):
    data, valid, grid = label_data(path, (0, foreground) if allowed is None else allowed, ignore)
    return data == foreground, valid, grid


def score_semantic(prediction, ground_truth, classes, ignore=255):
    """Return GT-row/prediction-column confusion on common valid pixels."""
    if not 2 <= len(classes) <= 32 or len(set(classes)) != len(classes) or ignore in classes:
        raise ValueError("Provide 2..32 distinct explicit class IDs excluding the ignore label")
    p, pv, pg = label_data(prediction, classes, ignore)
    g, gv, gg = label_data(ground_truth, classes, ignore)
    if p.shape != g.shape or pg != gg:
        raise ValueError("Prediction and reference must share the same grid")
    valid = pv & gv
    if not valid.any():
        raise ValueError("No common valid pixels")
    p, g = p[valid], g[valid]
    confusion = [[int(((g == a) & (p == b)).sum()) for b in classes] for a in classes]
    return semantic_metrics(confusion, classes)


def assess_mask(mask, valid):
    number = int(valid.sum())
    positive = int((mask & valid).sum())
    state = ("no_valid_pixels" if not number else "all_background" if not positive
             else "all_foreground" if number == positive else "nondegenerate")
    return {"state": state, "valid_pixels": number, "foreground_pixels": positive,
            "foreground_fraction": positive / number if number else None,
            "calibrated_confidence": None}


def score_masks(prediction, ground_truth, foreground, negatives, ignore):
    p, pv, pg = read_mask(prediction, ignore=255)
    g, gv, gg = read_mask(ground_truth, foreground, ignore, [foreground, *negatives])
    if p.shape != g.shape or pg != gg:
        raise ValueError("Prediction and reference must share the same grid")
    valid = pv & gv
    if not valid.any():
        raise ValueError("No common valid pixels")
    return metrics(counts(p[valid], g[valid])), valid, p, g


def compare_masks(first, second):
    a, av, ag = read_mask(first, ignore=255)
    b, bv, bg = read_mask(second, ignore=255)
    if a.shape != b.shape or ag != bg:
        raise ValueError("Predictions must share shape, CRS and transform")
    valid = av & bv
    if not valid.any():
        raise ValueError("No common valid pixels")
    difference = (a ^ b) & valid
    return {"joint_valid_pixels": int(valid.sum()), "disagreement_pixels": int(difference.sum()),
            "agreement_fraction": float(1 - difference.sum() / valid.sum()),
            "foreground_agreement_iou": metrics(counts(a[valid], b[valid]))["iou"]}, difference, valid, ag
