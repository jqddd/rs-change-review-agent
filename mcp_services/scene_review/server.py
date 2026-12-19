"""MCP interface for the non-detector stages of Scene C."""
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Literal

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from PIL import Image, PngImagePlugin
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

# Initialize native extensions before the stdio worker threads are started.
from algorithms.change_review.review import run as review_mask
from algorithms.change_statistics.report import analyze as analyze_statistics
from algorithms.image_quality import ImageQualityInspector
from algorithms.pair_grid.pair_grid import inspect_pair, restore_mask, tile_pair
from algorithms.preprocess.inference import deblur, denoise, histogram_match
from algorithms.registration import AlignmentInspector, PairRegistrar
from algorithms.registration.target import evaluate, load_rgb, windows
from agent_framework.m3_schedule import needs_grid
from mcp_services.common import (InferenceResult, absolute_path, operation_directory,
                                 operation_result, sha256, validate_image)

cv2.setNumThreads(1)
mcp = FastMCP("rs_scene_review_mcp", instructions="Local Scene C tools. Each operation writes unique outputs and preserves input files.")
ARTIFACTS = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)


def local(path, field):
    file = absolute_path(path, field)
    if not file.is_file():
        raise ValueError(f"{field} must be an existing local file")
    return file


def artifact(kind, path, **extra):
    return {"kind": kind, "path": str(path), **extra}


def emit(operation, output_dir, findings, started, **extra):
    directory = operation_directory(output_dir, operation)
    return operation_result(directory, operation, findings, started, **extra)


@mcp.tool(name="rs_check_image_quality", annotations=ARTIFACTS)
def quality(image_before: str, image_after: str, output_dir: str) -> InferenceResult:
    """Check illumination, clipping, texture and sharpness of native RGB256 pairs; emits heuristic measures."""
    started = perf_counter()
    a, b = local(image_before, "image_before"), local(image_after, "image_after")
    report = ImageQualityInspector().inspect(str(a), str(b))
    directory = operation_directory(output_dir, "image_quality")
    metrics = directory / "quality_metrics.json"
    metrics.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    findings = {key: report[key] for key in ("assessment", "threshold_profile", "heuristic_flags", "pair")}
    return operation_result(directory, "Image quality measurements", findings, started,
                            artifacts=[artifact("quality_measurements", metrics)], warnings=report["limitations"])


def _quality_gate(paths):
    flags = ImageQualityInspector().inspect(*map(str, paths))["heuristic_flags"]
    blocked = ("pair.insufficient_texture_for_sharpness_interpretation" in flags
               or any(flag.endswith(".low_texture_or_constant") for flag in flags)
               or any(f"pair.{phase}_has_lower_gradient_metrics" in flags and
                      f"{phase}.low_laplacian_variance_screening" in flags
                      for phase in ("before", "after")))
    return flags, blocked


def _target_alignment(a, b, x, y, allow_repair, output_dir, started):
    grid = inspect_pair(a, b)
    if (not grid["same_grid_metadata"] or any(
            grid[key]["crs"] or any(value is not None for value in grid[key]["nodata"])
            for key in ("before", "after"))):
        raise ValueError("M3 window requires comparable, fully valid RGB pixel grids")
    first, a_hash = load_rgb(a)
    second, b_hash = load_rgb(b)
    directory = operation_directory(output_dir, "target_alignment")
    crop = windows(first, second, x, y)
    originals = [directory / name for name in ("before.png", "after.png")]
    for image, path in zip(crop, originals):
        Image.fromarray(image).save(path)
    flags, poor_quality = _quality_gate(originals)
    if poor_quality:
        result = dict(status="unknown", reason="quality_gate_failed", accepted=False, repaired=False,
                      target=[x, y, 256, 256])
        pair = None
    else:
        result, pair = evaluate(first, second, x, y, allow_repair=allow_repair)
        if needs_grid(result["initial"]):
            from algorithms.registration.estimate import estimate_grid
            from algorithms.registration.structural import gray
            result["initial"]["rigid"]["estimate_grid"] = estimate_grid(gray(crop[0]), gray(crop[1]))
            result["grid_schedule"] = "measured"
        elif result["initial"]["status"] == "unknown":
            result["grid_schedule"] = "skipped_unchangeable_decision"
    result.update(source_sha256=[a_hash, b_hash], quality_flags=flags, allow_repair=allow_repair)
    artifacts = []
    if pair is not None:
        path_a, path_b = originals
        if result["repaired"]:
            path_b = directory / "corrected.png"
            Image.fromarray(pair[1]).save(path_b)
            flags, blocked = _quality_gate([path_a, path_b])
            result["recheck_quality_flags"] = flags
            if blocked:
                result.update(accepted=False, repaired=False, status="unknown",
                              reason="repair_quality_gate_failed")
                pair = None
    if pair is not None:
        result["verified_sha256"] = [sha256(path_a), sha256(path_b)]
        artifacts.extend([artifact("verified_before", path_a), artifact("verified_after", path_b)])
    warnings = ["Geometry only. Verify provenance and task suitability independently."]
    if result["repaired"]:
        result.update(reference_grid="T1", detection_gain_verified=False)
        warnings.append("T2 was resampled onto the T1 grid. Boundaries may move. "
                        "Geometric verification does not establish a gain in detection accuracy.")
    if [sha256(a), sha256(b)] != result["source_sha256"]:
        raise ValueError("Parent image changed while measuring geometry")
    evidence = directory / "geometry.json"
    evidence.write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")
    artifacts.append(artifact("geometry_evidence", evidence))
    summary = {k: v for k, v in result.items() if k not in ("initial", "recheck")}
    return operation_result(directory, "target_alignment", summary, started, artifacts=artifacts, warnings=warnings)


@mcp.tool(name="rs_check_image_alignment", annotations=ARTIFACTS)
def alignment(image_before: str, image_after: str, output_dir: str,
              target_x: int | None = None, target_y: int | None = None,
              allow_repair: bool = False) -> InferenceResult:
    """Inspect RGB256 translation. With both T1 window offsets, verify a native 256x256 RGB PNG/JPEG
    target. Only set allow_repair when a single full-support T2 translation is permitted. Inspect
    diagnostics.accepted before using verified_before/verified_after. Never infers source identity.
    """
    started = perf_counter()
    a, b = local(image_before, "image_before"), local(image_after, "image_after")
    if target_x is not None or target_y is not None or allow_repair:
        if target_x is None or target_y is None:
            raise ValueError("M3 requires both target_x and target_y")
        return _target_alignment(a, b, target_x, target_y, allow_repair, output_dir, started)
    result = AlignmentInspector().inspect(a, b)
    return emit("image_alignment", output_dir, result, started)


@mcp.tool(name="rs_correct_image_registration", annotations=ARTIFACTS)
def registration(image_before: str, image_after: str, output_dir: str) -> InferenceResult:
    """Attempt phase-initialized translation ECC for full-valid RGB256. Emits corrected T2 and a validity mask only when accepted."""
    started = perf_counter()
    a, b = local(image_before, "image_before"), local(image_after, "image_after")
    report = PairRegistrar().register(a, b)
    after, valid = report.pop("aligned_image"), report.pop("valid_mask")
    directory = operation_directory(output_dir, "registration")
    artifacts = []
    report["direct_full_valid_detector_input"] = bool(valid is not None and valid.all())
    if after is not None:
        image_path, valid_path = directory / "aligned_after.png", directory / "valid_mask.png"
        metadata = PngImagePlugin.PngInfo()
        if not valid.all():
            metadata.add_text("NoData_mask", str(valid_path))
        Image.fromarray(after).save(image_path, pnginfo=metadata)
        Image.fromarray(valid).save(valid_path)
        pair = directory / "pair.json"
        pair.write_text(json.dumps({"image_before": str(a), "image_after": str(image_path),
                                   "valid_after": str(valid_path), "transform": report["transform"]}, indent=2), encoding="utf-8")
        artifacts.extend([artifact("registered_image", image_path), artifact("valid_mask", valid_path),
                          artifact("registered_pair", pair)])
    return operation_result(directory, "Registration attempt", report, started, artifacts=artifacts,
                            warnings=report["warnings"])


def grid_inputs(before, after):
    a, b = local(before, "image_before"), local(after, "image_after")
    formats = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    if a.suffix.lower() not in formats or b.suffix.lower() not in formats:
        raise ValueError("Expected local PNG, JPEG or TIFF inputs")
    return a, b


@mcp.tool(name="rs_inspect_pair_grid", annotations=ARTIFACTS)
def grid(image_before: str, image_after: str, output_dir: str) -> InferenceResult:
    """Inspect T1/T2 size, band count, CRS, transform and NoData grid metadata."""
    started = perf_counter()
    metadata = inspect_pair(*grid_inputs(image_before, image_after))
    return emit("pair_grid", output_dir, metadata, started)


@mcp.tool(name="rs_prepare_pair_tiles", annotations=ARTIFACTS)
def tiles(image_before: str, image_after: str, output_dir: str, pixel_aligned: bool = False,
          valid_after: str | None = None) -> InferenceResult:
    """Coordinate RGB8 grids and emit nonoverlapping 256 tiles, common validity and a batch manifest. Set pixel_aligned for known pixel-only pairs."""
    started = perf_counter()
    a, b = grid_inputs(image_before, image_after)
    info = inspect_pair(a, b)["before"]
    if ((info["width"] + 255) // 256) * ((info["height"] + 255) // 256) > 256:
        raise ValueError("Select an input area of at most 256 tiles per request")
    validity = local(valid_after, "valid_after") if valid_after else None
    directory = operation_directory(output_dir, "prepared_pair")
    manifest = tile_pair(a, b, directory / "tiles", pixel_aligned=pixel_aligned, valid_after=validity)
    data = json.loads(manifest.read_text(encoding="utf-8"))
    return operation_result(directory, "Prepared paired tiles", {"batch": data["batch"], "tiles": len(data["tiles"]),
                            "valid_pixels": data["valid_pixels"]}, started,
                            artifacts=[artifact("tile_manifest", manifest)])


@mcp.tool(name="rs_restore_change_mask", annotations=ARTIFACTS)
def restore(tile_manifest: str, prediction_manifest: str, output_dir: str) -> InferenceResult:
    """Restore a batch-bound binary tile prediction to T1 GeoTIFF. Missing coverage is 255 NoData."""
    started = perf_counter()
    manifest = local(tile_manifest, "tile_manifest")
    coverage = local(prediction_manifest, "prediction_manifest")
    source = json.loads(manifest.read_text(encoding="utf-8"))
    predictions = json.loads(coverage.read_text(encoding="utf-8"))
    if predictions["batch"] != source["batch"] or len(source["tiles"]) > 256:
        raise ValueError("Incompatible prediction batch or more than 256 tiles")
    if source["size"] != 256 or [t["id"] for t in source["tiles"]] != [t["tile_id"] for t in predictions["tiles"]]:
        raise ValueError("Invalid tile manifest")
    directory = operation_directory(output_dir, "restored_mask")
    mask = directory / "mask_label.tif"
    restore_mask(manifest, [(file.stem, file) for file in coverage.parent.glob("*.png")], mask)
    skipped = sum(row["status"] == "skipped" for row in predictions["tiles"])
    return operation_result(directory, "Restored T1 mask",
                            {"batch": source["batch"], "skipped_tiles": skipped, "nodata": 255}, started,
                            artifacts=[artifact("mask_label", mask)])


def rgb_image(path, field):
    file = validate_image(path, field)
    with Image.open(file) as image:
        return file, np.asarray(image)


def write_rgb(operation, output_dir, image, source, started, **settings):
    directory = operation_directory(output_dir, operation)
    path = directory / "derived.png"
    Image.fromarray(image).save(path)
    return operation_result(directory, operation, settings, started, artifacts=[artifact("derived_image", path)],
                            provenance={"source": str(source), "source_sha256": sha256(source)})


@mcp.tool(name="rs_match_image_histograms", annotations=ARTIFACTS)
def match(image_before: str, image_after: str, output_dir: str) -> InferenceResult:
    """Match T2 per-band RGB histogram to T1 on native full-valid RGB256; preserves spatial coordinates."""
    started = perf_counter()
    _, before = rgb_image(image_before, "image_before")
    path, after = rgb_image(image_after, "image_after")
    return write_rgb("histogram_matching", output_dir, histogram_match(before, after), path, started,
                     reference_image=image_before, reference_sha256=sha256(Path(image_before)))


@mcp.tool(name="rs_denoise_image", annotations=ARTIFACTS)
def denoise_image(image_path: str, output_dir: str,
                  method: Literal["nlmeans", "bilateral", "median", "gaussian"] = "nlmeans") -> InferenceResult:
    """Apply a classical denoising method with its default parameters to one full-valid RGB256 tile."""
    started = perf_counter()
    path, rgb = rgb_image(image_path, "image_path")
    return write_rgb("denoise", output_dir, denoise(rgb, method), path, started, method=method)


@mcp.tool(name="rs_sharpen_image", annotations=ARTIFACTS)
def sharpen(image_path: str, output_dir: str, sigma: float = Field(default=1.0, gt=0, le=5),
            amount: float = Field(default=1.5, ge=0, le=4)) -> InferenceResult:
    """Use unsharp masking as a sharpening candidate for one full-valid RGB256 tile."""
    started = perf_counter()
    path, rgb = rgb_image(image_path, "image_path")
    return write_rgb("unsharp", output_dir, deblur(rgb, sigma=sigma, amount=amount), path, started,
                     sigma=sigma, amount=amount)


@mcp.tool(name="rs_review_change_mask", annotations=ARTIFACTS)
def review(mask_path: str, output_dir: str, fully_valid: bool = False, valid_mask: str | None = None,
           peer_mask: str | None = None, probability_path: str | None = None, foreground_id: Literal[1,255] = 1,
           methods: list[Literal["sieve", "remove_specks", "fill_holes"]] | None = None,
           min_pixels: int = Field(default=16, ge=1, le=65536), connectivity: Literal[4,8] = 8) -> InferenceResult:
    """Find suspicious regions in aligned binary PNG or TIFF labels. Optional peer/probability and filters produce evidence and unapplied candidates."""
    started = perf_counter()
    mask = local(mask_path, "mask_path")
    if mask.suffix.lower() not in {".tif", ".tiff"}:
        with Image.open(mask) as image:
            if image.format != "PNG" or image.width * image.height > 16_777_216:
                raise ValueError("Expected a binary PNG no larger than 16 megapixels, or a TIFF label")
    request = {"mask": {"path": str(mask), "foreground": foreground_id},
               "fully_valid": fully_valid, "methods": methods or [], "size": min_pixels, "connectivity": connectivity}
    if valid_mask:
        request["valid"] = {"path": str(local(valid_mask, "valid_mask")), "foreground": 1}
    if peer_mask:
        request["peer"] = {"path": str(local(peer_mask, "peer_mask")), "foreground": foreground_id}
    if probability_path:
        request["probability"] = str(local(probability_path, "probability_path"))
    root = absolute_path(output_dir, "output_dir")
    directory = review_mask(request, root, root)
    report_path = directory / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    artifacts = [artifact("mask_review_report", report_path)]
    artifacts.extend(artifact("candidate_mask", directory / row["mask"], method=name)
                     for name, row in report["candidates"].items())
    for name, filename in (("disagreement", report.get("disagreement_file")), ("entropy", "entropy_bits.npy")):
        if filename and (directory / filename).is_file():
            artifacts.append(artifact(name, directory / filename))
    findings = {"valid_pixels": report["valid_pixels"], "region_count": len(report["regions"]),
                "suspect_regions": [row for row in report["regions"] if row["below_size"]][:20],
                "candidates": report["candidates"], "applied": False, "peer_agreement": report.get("peer_agreement")}
    return operation_result(directory, "Mask review candidates", findings, started, artifacts=artifacts)


@mcp.tool(name="rs_summarize_change_statistics", annotations=ARTIFACTS)
def statistics(analysis_manifest: str, output_dir: str) -> InferenceResult:
    """Compute scene statistics from mask and questions/inputs JSON. Supports counts, area, regions, ROI, vectors and zones. Captions use rs_mci_describe_changes separately."""
    started = perf_counter()
    path = local(analysis_manifest, "analysis_manifest")
    request = json.loads(path.read_text(encoding="utf-8-sig"))
    for wanted in request["questions"].values():
        if "description" in wanted:
            raise ValueError("Use the separate rs_mci_describe_changes tool for descriptions")
    # Read relative paths against the manifest. Write all derived data in the tool's run.
    for source in request["inputs"].values():
        for key in ("mask", "valid_mask", "zones"):
            if key in source:
                source[key] = str(local(str(path.parent / source[key]), key))
        if "comparison" in source:
            for key in ("before", "after"):
                source["comparison"][key] = str(local(str(path.parent / source["comparison"][key]), key))
    directory = operation_directory(output_dir, "change_statistics")
    result = analyze_statistics(request, directory)
    if not any(item["status"] == "ok" for item in result.values()):
        raise ValueError(f"No valid statistics input: {result}")
    report = directory / "statistics.json"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    artifacts = [artifact("change_statistics", report)]
    for row in result.values():
        for key in ("comparison", "vectors"):
            if row.get(key, {}).get("path"):
                artifacts.append(artifact(key, Path(row[key]["path"])))
    compact = {scene: {key: value for key, value in row.items() if key != "regions"}
               for scene, row in result.items()}
    return operation_result(directory, "Change statistics", compact, started, artifacts=artifacts)


if __name__ == "__main__":
    mcp.run(transport="stdio")
