"""Optional summaries of verified specialist candidate masks on their native output grid."""
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window, transform

from .scene_spatial import InputNeeded, _json, commit_products, derived_products, digest, metric_options


# Only single binary candidate products with a separate, same-grid validity mask.
# Damage levels, raw pre-filter flood predictions, point clouds and time series do not qualify.
CANDIDATES = {
    "spectral": ("rs_irmad_detect_spectral_changes", "mask_label"),
    "crop_probabilities": ("rs_dynamicworld_detect_crop_conversions", "candidate_mask"),
    "new_flood": ("rs_sentinel1_detect_new_flood", "new_flood_candidate"),
    "sar_triplet": ("rs_floodvit_detect_sar_floods", "mask_label"),
    "optical_water": ("rs_worldfloods_compare_optical_water", "mask_label"),
    "dnbr": ("rs_dnbr_detect_burn_changes", "mask_label"),
    "hls_burn": ("rs_prithvi_segment_burn_scars", "mask_label"),
    "landslide": ("rs_bbunet_detect_new_landslides", "mask_label"),
    "sar_pair": ("rs_sar_detect_general_changes", "mask_label"),
    "urban": ("rs_fc_siam_diff_detect_urban_changes", "mask_label"),
    "hyperspectral": ("rs_cva_detect_hyperspectral_changes", "mask_label"),
    "open": ("rs_anychange_detect_candidates", "mask_label"),
}


def _grid(profile, doc):
    if profile == "crop_probabilities":
        source = doc["observations"][0]["probabilities"]
    elif profile == "dnbr":
        source = doc["before"]["nir"]["path"]
    elif profile in ("landslide", "urban", "hyperspectral"):
        source = doc["before"]["bands"][0]["path"]
    else:
        role = {"sar_triplet": "post_event", "hls_burn": "observation"}.get(profile, "before")
        source = doc[role]["path"]
    with rasterio.open(source, driver="GTiff") as ds:
        width, height, crs, affine = ds.width, ds.height, ds.crs, ds.transform
    if profile == "urban":
        window = Window(**doc["window"])
        width, height, affine = window.width, window.height, transform(window, affine)
    if (not crs or affine.is_identity or affine.is_degenerate or not np.isfinite(affine).all()
            or width * height > 4096**2):
        raise InputNeeded("unsupported_product_grid", "native_grid")
    return width, height, crs, affine


def bind_products(profile, doc, question, options):
    width, height, crs, affine = _grid(profile, doc)
    area = abs(affine.determinant) * crs.linear_units_factor[1]**2 if crs.is_projected else None
    opts = metric_options(width, height, area, question, options)
    if "comparison" in opts["metrics"] and profile != "open":
        raise InputNeeded("comparison_requires_optical_rgb_pair", "products")
    return {"profile": profile, "options": opts}


def analyze_candidates(run, binding, manifest, trace, calls):
    profile = binding["profile"]
    tool, kind = CANDIDATES[profile]
    if profile == "open" and trace["intent"]["operation"] == "point":
        tool = "rs_anychange_query_point"
    delivery, = trace["deliveries"]
    call = calls[-1]
    if not call["ok"] or call["tool"] != tool or delivery["tool"] != tool:
        raise ValueError("Incompatible candidate output")
    evidence = {row["path"]: row["sha256"] for row in call["verified_artifacts"]}
    artifacts = delivery["artifacts"]
    paths = [Path(artifacts[k]) for k in (kind, "valid_mask")]

    def verify():
        if any(not path.resolve().is_relative_to(run) or digest(path) != evidence[str(path)] for path in paths):
            raise ValueError("Candidate or validity mask changed")

    verify()
    doc = json.loads(manifest.read_bytes())
    grid = _grid(profile, doc)
    options = bind_products(profile, doc, "", binding["options"])["options"]
    with rasterio.open(paths[0], driver="GTiff") as label, rasterio.open(paths[1], driver="GTiff") as support:
        if any((s.width, s.height, s.crs, s.transform) != grid or s.dtypes != ("uint8",)
               or len(s.files) != 1 for s in (label, support)) or label.nodata != 255:
            raise ValueError("Candidate product grid or encoding mismatch")
        mask, valid = label.read(1), support.read(1)
        if (not np.isin(valid, [0, 1]).all() or not np.isin(mask, [0, 1, 255]).all()
                or not np.array_equal(mask != 255, valid == 1)
                or not np.array_equal(label.read_masks(1) == 255, valid == 1)):
            raise ValueError("Conflicting candidate support")
        total, covered, candidates = mask.size, int(valid.sum()), int((mask == 1).sum())
        del mask, valid
    diagnostics = call["result"]["diagnostics"]
    count_field = {"new_flood": "new_flood_candidate_pixels", "sar_triplet": "flood_pixels"}.get(
        profile, "candidate_pixels")
    valid_count = diagnostics.get("valid_pixels", diagnostics.get("jointly_clear_valid_pixels", covered))
    if not covered or valid_count != covered or diagnostics.get(count_field, candidates) != candidates:
        raise ValueError("Candidate count mismatch")
    folder = run / "pending-products"
    folder.mkdir(mode=0o700)
    files = {}
    sources = (doc["before"]["path"], doc["after"]["path"]) if profile == "open" else ()
    report, summary, missing = derived_products(folder, files, paths[0], sources, options, covered, total)
    if missing:
        return {"status": "needs_review", "reason_code": "requested_products_incomplete", "missing": missing}
    if summary["changed_pixels"] != candidates:
        raise ValueError("Derived count mismatch")
    report.update(task_id=trace["intent"]["task"], profile=profile, source_kind=kind, candidate_only=True,
                  source_sha256=evidence[str(paths[0])], valid_mask_sha256=evidence[str(paths[1])],
                  coverage=summary, estimate_only=True, geometry_verified=False, nodata=255)
    files["statistics"] = folder / "report.json"
    _json(files["statistics"], report)
    verify()
    return commit_products(folder, files, summary)
