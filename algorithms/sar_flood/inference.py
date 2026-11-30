"""UN-SPIDER-inspired local flood-change baseline with explicit physical units.

This is deliberately NOT a numerical reproduction of the GEE tutorial's dB
after/before quotient. We smooth linear sigma0 power and use after/before power
ratio < a separately declared policy threshold, then water/terrain/size filters.
"""
from __future__ import annotations

from datetime import date
import hashlib
import json
import math
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
import rasterio
from scipy import ndimage

SCHEMA = "0.1"
SOURCE = "https://un-spider.org/advisory-support/recommended-practices/recommended-practice-google-earth-engine-flood-mapping/step-by-step"
METHOD = "after_before_linear_power_ratio"
FLOAT_NODATA = -9999.0
MASK_NODATA = 255
MAX_RASTER_PIXELS = 4_194_304


def absolute_file(value, field):
    if not isinstance(value, str) or not value.strip() or not Path(value).is_absolute():
        raise ValueError(f"{field} must be an absolute local file path")
    path = Path(value).resolve()
    if not path.is_file():
        raise ValueError(f"{field} file missing: {path}")
    return path


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_json(path, field):
    path = absolute_file(str(path), field)
    try:
        result = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read {field} JSON: {path}") from exc
    if not isinstance(result, dict):
        raise ValueError(f"{field} must contain a JSON object")
    return path, result


def parse_date(value, field):
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an ISO YYYY-MM-DD date") from exc


def require_metadata(item, field):
    if not isinstance(item, dict):
        raise ValueError(f"{field} must be an object with path and SAR metadata")
    if item.get("sensor") != "Sentinel-1" or item.get("instrument_mode") != "IW":
        raise ValueError(f"{field}: this profile requires Sentinel-1 IW sigma0 data")
    if item.get("polarization") not in {"VV", "VH"}:
        raise ValueError(f"{field}.polarization must be VV or VH")
    if item.get("orbit_direction") not in {"ASCENDING", "DESCENDING"}:
        raise ValueError(f"{field}.orbit_direction must be ASCENDING or DESCENDING")
    orbit = item.get("relative_orbit")
    if not isinstance(orbit, int) or isinstance(orbit, bool) or not 1 <= orbit <= 175:
        raise ValueError(f"{field}.relative_orbit must be an integer from 1 to 175")
    if item.get("units") not in {"sigma0_db", "sigma0_linear_power"}:
        raise ValueError(f"{field}.units must explicitly be sigma0_db or sigma0_linear_power; SAR screenshots/amplitude are unsupported")
    if item.get("radiometric_calibrated") is not True or item.get("terrain_corrected") is not True:
        raise ValueError(f"{field} must be radiometrically calibrated and terrain corrected before this tool")
    if not isinstance(item.get("source_id"), str) or not item["source_id"].strip():
        raise ValueError(f"{field}.source_id is required for provenance")
    parse_date(item.get("date"), f"{field}.date")


def load_policy(value):
    path, policy = load_json(value, "policy_profile")
    if policy.get("schema_version") != SCHEMA or policy.get("method") != METHOD:
        raise ValueError("policy_profile must use schema_version=0.1 and method=after_before_linear_power_ratio")
    if not isinstance(policy.get("profile_id"), str) or not policy["profile_id"].strip():
        raise ValueError("policy_profile.profile_id must be non-empty")
    if policy.get("calibration_status") != "unvalidated_research":
        raise ValueError("This first release only supports explicitly unvalidated_research policies; no calibrated operational profile is registered")
    bounds = {"ratio_threshold": (0, 1), "post_event_water_max_db": (-80, 10),
              "max_slope_degrees": (0, 90), "smoothing_min_valid_fraction": (0, 1)}
    for name, (lower, upper) in bounds.items():
        number = policy.get(name)
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or not lower < number <= upper:
            raise ValueError(f"policy {name} must be finite in ({lower},{upper}]")
    if policy["ratio_threshold"] >= 1:
        raise ValueError("ratio_threshold must be strictly below 1 for backscatter decrease")
    for name, lower, upper in (("smoothing_radius_pixels", 0, 32), ("min_component_pixels", 1, 1000000), ("max_pre_water_age_days", 0, 3660)):
        number = policy.get(name)
        if isinstance(number, bool) or not isinstance(number, int) or not lower <= number <= upper:
            raise ValueError(f"policy {name} must be an integer in [{lower},{upper}]")
    if policy.get("connectivity") not in (4, 8):
        raise ValueError("policy connectivity must be 4 or 8")
    return path, policy


def read_raster(item, field, reference=None, *, binary=False):
    if isinstance(item, str):
        item = {"path": item}
    if not isinstance(item, dict):
        raise ValueError(f"{field} raster reference is required")
    path = absolute_file(item.get("path"), f"{field}.path")
    if path.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError(f"{field} must be a georeferenced GeoTIFF, not an image screenshot")
    with rasterio.open(path) as dataset:
        if dataset.height * dataset.width > MAX_RASTER_PIXELS:
            raise ValueError(f"{field}: raster exceeds {MAX_RASTER_PIXELS} pixels; prepare aligned tiles explicitly before calling")
        if dataset.crs is None:
            raise ValueError(f"{field}: CRS is required")
        band = item.get("band", 1)
        if dataset.count != 1 and "band" not in item:
            raise ValueError(f"{field}: multiband data requires an explicit band index")
        if not isinstance(band, int) or isinstance(band, bool) or not 1 <= band <= dataset.count:
            raise ValueError(f"{field}: invalid band index")
        profile = dataset.profile.copy()
        grid = {"height": dataset.height, "width": dataset.width, "crs": dataset.crs,
                "transform": dataset.transform}
        if reference is not None and (grid["height"] != reference["height"] or grid["width"] != reference["width"]
                or grid["crs"] != reference["crs"]
                or not np.allclose(tuple(grid["transform"]), tuple(reference["transform"]), rtol=0, atol=1e-9)):
            raise ValueError(f"{field}: grid/CRS/transform mismatch; pre-align rasters explicitly")
        values = dataset.read(band).astype(np.float64)
        valid = (dataset.read_masks(band) > 0) & np.isfinite(values)
        if binary and not np.isin(values[valid], (0, 1)).all():
            raise ValueError(f"{field}: valid mask values must be 0/1; mark missing pixels with NoData")
    return values, valid, grid, profile, {"path": str(path), "sha256": sha256(path), "band": band}


def to_power(values, valid, units):
    result = np.zeros_like(values, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        result[valid] = np.power(10.0, values[valid] / 10.0) if units == "sigma0_db" else values[valid]
    if np.any(~np.isfinite(result[valid])) or np.any(result[valid] <= 0):
        raise ValueError("Valid calibrated sigma0 linear power must be finite and positive")
    return result


def smooth_power(values, valid, radius, min_fraction):
    if radius == 0:
        return values.copy(), valid.copy()
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    kernel = (x * x + y * y <= radius * radius).astype(np.float64)
    weights = ndimage.convolve(valid.astype(np.float64), kernel, mode="constant", cval=0)
    total = ndimage.convolve(np.where(valid, values, 0), kernel, mode="constant", cval=0)
    supported = valid & (weights >= kernel.sum() * min_fraction)
    result = np.divide(total, weights, out=np.zeros_like(total), where=weights > 0)
    return result, supported


def write_raster(path, values, valid, profile, *, binary=False):
    output = np.where(valid, values, MASK_NODATA if binary else FLOAT_NODATA).astype(np.uint8 if binary else np.float32)
    settings = profile.copy()
    settings.update(driver="GTiff", count=1, dtype=output.dtype.name, nodata=MASK_NODATA if binary else FLOAT_NODATA,
                    compress="deflate")
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(path, "w", **settings) as dataset:
            dataset.write(output, 1)
            dataset.write_mask(valid.astype(np.uint8) * 255)
    if not path.is_file() or not path.stat().st_size:
        raise OSError(f"Output was not written: {path}")


def analyze(analysis_manifest: str, output_dir: str):
    """Process prepared geospatial arrays; never fetch or calibrate raw Sentinel-1."""
    started = time.perf_counter()
    manifest_path, manifest = load_json(analysis_manifest, "analysis_manifest")
    if manifest.get("schema_version") != SCHEMA or manifest.get("task_id") != "T08":
        raise ValueError("Expected T08 analysis_manifest schema_version=0.1")
    before, after = manifest.get("before"), manifest.get("after")
    require_metadata(before, "before")
    require_metadata(after, "after")
    for key in ("polarization", "orbit_direction", "relative_orbit", "instrument_mode"):
        if before[key] != after[key]:
            raise ValueError(f"Before/after {key} must match")
    before_date, after_date = parse_date(before["date"], "before.date"), parse_date(after["date"], "after.date")
    event_date = parse_date(manifest.get("event_date"), "event_date")
    if not before_date < event_date <= after_date:
        raise ValueError("Require before.date < event_date <= after.date; temporal order cannot be reversed")
    policy_path, policy = load_policy(manifest.get("policy_profile"))
    for name in ("pre_event_water", "permanent_water", "slope"):
        if not isinstance(manifest.get(name), dict):
            raise ValueError(f"{name} raster and metadata are required; missing auxiliaries cannot be silently skipped")
    water_date = parse_date(manifest["pre_event_water"].get("reference_date"), "pre_event_water.reference_date")
    permanent_date = parse_date(manifest["permanent_water"].get("reference_end_date"), "permanent_water.reference_end_date")
    if water_date > before_date or permanent_date > before_date:
        raise ValueError("Pre-event/permanent-water reference must not use future event observations")
    if (before_date - water_date).days > policy["max_pre_water_age_days"]:
        raise ValueError("Pre-event-water reference is older than the policy allows")
    if manifest["slope"].get("units") != "degree":
        raise ValueError("Slope must explicitly use degree units, not percent")
    first, valid_a, grid, profile, record_a = read_raster(before, "before")
    second, valid_b, _, _, record_b = read_raster(after, "after", grid)
    permanent, valid_permanent, _, _, record_permanent = read_raster(manifest["permanent_water"], "permanent_water", grid, binary=True)
    pre_water, valid_water, _, _, record_water = read_raster(manifest["pre_event_water"], "pre_event_water", grid, binary=True)
    slope, valid_slope, _, _, record_slope = read_raster(manifest["slope"], "slope", grid)
    if np.any((slope[valid_slope] < 0) | (slope[valid_slope] > 90)):
        raise ValueError("Slope degrees must be between 0 and 90")
    valid = valid_a & valid_b & valid_permanent & valid_water & valid_slope
    records = {"before": record_a, "after": record_b, "permanent_water": record_permanent,
               "pre_event_water": record_water, "slope": record_slope}
    if manifest.get("valid_mask"):
        quality, quality_valid, _, _, records["valid_mask"] = read_raster(manifest["valid_mask"], "valid_mask", grid, binary=True)
        valid &= quality_valid & (quality == 1)
    if not np.any(valid):
        raise ValueError("No common valid pixels remain")
    # Use identical valid neighborhoods in both periods. Otherwise an outlier
    # visible only in one period can create artificial ratio changes at NoData edges.
    smoothing_valid = valid.copy()
    power_a, support_a = smooth_power(to_power(first, smoothing_valid, before["units"]), smoothing_valid,
        policy["smoothing_radius_pixels"], policy["smoothing_min_valid_fraction"])
    power_b, support_b = smooth_power(to_power(second, smoothing_valid, after["units"]), smoothing_valid,
        policy["smoothing_radius_pixels"], policy["smoothing_min_valid_fraction"])
    valid &= support_a & support_b
    if not np.any(valid):
        raise ValueError("No valid pixels retain sufficient smoothing support")
    ratio = np.divide(power_b, power_a, out=np.ones_like(first), where=power_a > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        delta_db = 10 * np.log10(ratio)
        post_db = 10 * np.log10(power_b)
    raw = valid & (ratio < policy["ratio_threshold"]) & (post_db <= policy["post_event_water_max_db"])
    retained = raw.copy()
    counts = {"raw_candidate_pixels": int(raw.sum())}
    for key, exclusion in (("permanent_water", permanent == 1), ("pre_event_water", pre_water == 1),
                           ("slope", slope > policy["max_slope_degrees"])):
        counts[f"excluded_{key}_pixels"] = int(np.count_nonzero(retained & exclusion))
        retained &= ~exclusion
    structure = ndimage.generate_binary_structure(2, 2 if policy["connectivity"] == 8 else 1)
    components, n_components = ndimage.label(retained, structure=structure)
    sizes = np.bincount(components.ravel())
    keep = sizes >= policy["min_component_pixels"]
    keep[0] = False
    final = keep[components] & valid
    counts["removed_small_component_pixels"] = int(np.count_nonzero(retained & ~final))
    counts["candidate_component_count_before_size_filter"] = int(n_components)
    counts["retained_component_count"] = int(np.count_nonzero(keep))
    counts["new_flood_candidate_pixels"] = int(final.sum())
    counts["valid_pixels"] = int(valid.sum())
    out = Path(output_dir)
    if not out.is_absolute() or (out.exists() and not out.is_dir()):
        raise ValueError("output_dir must be an absolute directory path")
    run_id = "sar_flood_" + uuid4().hex
    run_dir = out.resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    artifacts = []
    spatial = {"shape": [grid["height"], grid["width"]], "crs": str(grid["crs"]),
               "transform": list(grid["transform"]), "reference": record_a["path"],
               "grid_alignment": "validated, no resampling", "coordinates": "source georeferenced grid"}
    outputs = [("power_ratio_after_before", ratio, False), ("backscatter_change_db", delta_db, False),
               ("raw_flood_candidate", raw, True), ("new_flood_candidate", final, True)]
    for kind, values, binary in outputs:
        path = run_dir / (kind + ".tif")
        write_raster(path, values, valid, profile, binary=binary)
        artifact = {"kind": kind, "path": str(path), "nodata": MASK_NODATA if binary else FLOAT_NODATA,
                    "encoding": "uint8" if binary else "float32", **spatial}
        if binary:
            artifact["labels"] = {"0": "not_candidate", "1": "potential_new_open_water_flood", "255": "invalid"}
        artifacts.append(artifact)
    valid_path = run_dir / "valid_mask.tif"
    # All grid cells carry an explicit 0/1 validity code; 0 here is not NoData.
    settings = profile.copy()
    settings.update(driver="GTiff", count=1, dtype="uint8", nodata=None, compress="deflate")
    with rasterio.open(valid_path, "w", **settings) as dataset:
        dataset.write(valid.astype(np.uint8), 1)
    artifacts.append({"kind": "valid_mask", "path": str(valid_path), "encoding": "uint8",
                      "labels": {"0": "invalid", "1": "valid"}, **spatial})
    record_path = run_dir / "result.json"
    artifacts.append({"kind": "run_record", "path": str(record_path)})
    warnings = ["Unvalidated research thresholds: output is an open-water flood candidate, not a confirmed inundation map.",
        "This local variant uses linear power ratio, not the tutorial's dB-value quotient; no original GEE numerical equivalence is claimed.",
        "Calibration, orbit, polarization and source dates are caller declarations; raw Sentinel-1 metadata/calibration are not reconstructed here.",
        "Urban double-bounce, vegetation-covered flooding, wet soil, shadow and observation-geometry effects require independent validation."]
    data_kind = manifest.get("data_kind", "unspecified")
    if data_kind == "synthetic_fixture":
        warnings.append("Synthetic GeoTIFF fixture: proves execution/logic only, not real flood accuracy.")
    result = {"schema_version": SCHEMA, "run_id": run_id,
        "summary": f"{counts['new_flood_candidate_pixels']} potential newly inundated open-water pixels after explicit water, terrain and component filters.",
        "artifacts": artifacts, "diagnostics": {**counts, "area_unit": "pixel",
            "filters_applied": {"pre_event_water": True, "permanent_water": True, "slope": True,
                                "component_size": True, "smoothing": policy["smoothing_radius_pixels"] > 0,
                                "quality_mask": bool(manifest.get("valid_mask"))},
            "policy_calibrated_for_operational_use": False},
        "warnings": warnings, "elapsed_seconds": time.perf_counter() - started,
        "provenance": {"algorithm": "UN-SPIDER-inspired Sentinel-1 local power-ratio baseline", "task_id": "T08",
            "device": "cpu", "source": SOURCE, "method": METHOD, "comparison": "ratio < threshold and post-event dB <= water threshold",
            "db_difference_definition": "10*log10(smoothed_after_power/smoothed_before_power)",
            "manifest": {"path": str(manifest_path), "sha256": sha256(manifest_path)},
            "policy": {"path": str(policy_path), "sha256": sha256(policy_path), "configuration": policy},
            "inputs": records, "sar_metadata": {"before": before, "after": after}, "data_kind": data_kind,
            "raw_calibration_performed": False, "resampling_performed": False,
            "online_data_access": False, "numpy": np.__version__, "rasterio": rasterio.__version__}}
    record_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
