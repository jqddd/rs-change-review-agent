"""Scene C M1/M2 adapter for the existing scene_review MCP service."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, PngImagePlugin
import rasterio
from rasterio.enums import ColorInterp
from rasterio.windows import Window

from agent_framework.scene_inputs import assess_pair_quality


_FORMATS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
_RGB = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
_ORIENTATION = 274


def _sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _refuse(reason, *, quality="unusable", paths=(None, None, None), valid_pixels=None):
    return dict(before=paths[0], after=paths[1], support=paths[2], quality_usable=False,
                quality=quality, flags=[], reason=reason, valid_pixels=valid_pixels)


async def _call(invoke, tool, before, after, output):
    output.mkdir()
    response = await invoke("scene_review", tool, {
        "image_before": str(before), "image_after": str(after), "output_dir": str(output),
    })
    if not isinstance(response, dict) or response.get("isError") is not False:
        raise RuntimeError(f"{tool} did not return an MCP success result")
    result = response.get("structuredContent")
    content = response.get("content")
    if (not isinstance(result, dict) or result.get("schema_version") != "0.1"
            or not isinstance(result.get("diagnostics"), dict) or not isinstance(content, list)
            or len(content) != 1 or not isinstance(content[0], dict)
            or content[0].get("type") != "text" or not isinstance(content[0].get("text"), str)
            or json.loads(content[0]["text"]) != result):
        raise ValueError(f"{tool} returned inconsistent MCP content")
    record = _artifact(result, "run_record", "result.json", output)
    if json.loads(record.read_text(encoding="utf-8")) != result:
        raise ValueError(f"{tool} run record differs from the MCP response")
    return result


def _artifact(result, kind, filename, output):
    run_id = result.get("run_id")
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id or run_id == "..":
        raise ValueError("Invalid scene_review run ID")
    artifacts = result.get("artifacts")
    if not isinstance(artifacts, list) or any(not isinstance(item, dict) for item in artifacts):
        raise ValueError("Invalid scene_review artifact list")
    found = [item.get("path") for item in artifacts if item.get("kind") == kind]
    expected = output / run_id / filename
    if (len(found) != 1 or not isinstance(found[0], str) or Path(found[0]) != expected
            or expected.resolve(strict=True) != expected or not expected.is_file()):
        raise ValueError(f"Invalid scene_review {kind} artifact path")
    return expected


def _metadata(dataset):
    return dict(width=dataset.width, height=dataset.height, bands=dataset.count,
                dtype=list(dataset.dtypes), nodata=[str(v) if v is not None else None for v in dataset.nodatavals],
                crs=dataset.crs.to_wkt() if dataset.crs else None, transform=list(dataset.transform)[:6])


def _png_view_issue(path):
    # Pillow may expose an acTL image as one frame and read EXIF only up to IDAT.
    with path.open("rb") as png:
        png.seek(8)
        size = path.stat().st_size
        while True:
            header = png.read(8)
            if len(header) != 8:
                raise ValueError("Truncated PNG chunk header")
            length = int.from_bytes(header[:4], "big")
            kind = header[4:]
            end = png.tell() + length + 4
            if end > size:
                raise ValueError("Truncated PNG chunk")
            if kind in {b"acTL", b"fcTL", b"fdAT"}:
                return "ambiguous_source_frames"
            if kind == b"eXIf":
                exif = Image.Exif()
                exif.load(png.read(length))
                if exif.get(_ORIENTATION, 1) != 1:
                    return "ambiguous_source_orientation"
            if kind == b"IEND":
                return None
            png.seek(end)


def _source_view_issue(path):
    with Image.open(path) as image:
        if image.format == "PNG":
            issue = _png_view_issue(path)
            if issue:
                return issue
        if getattr(image, "n_frames", 1) != 1:
            return "ambiguous_source_frames"
        if image.getexif().get(_ORIENTATION, 1) != 1:
            return "ambiguous_source_orientation"
    return None


def _read_window(dataset, target):
    window = Window(*target)
    rgb = dataset.read((1, 2, 3), window=window).transpose(1, 2, 0)
    support = dataset.read_masks((1, 2, 3), window=window).min(axis=0) == 255
    if dataset.count == 4:
        support &= dataset.read(4, window=window) == 255
    native_png = False
    explicit_unknown = False
    if dataset.driver in {"PNG", "JPEG"}:
        with Image.open(dataset.name) as image:
            explicit_unknown = (
                any("nodata" in key.casefold().replace("_", "") for key in image.info)
                or str(image.info.get("fully_valid", "")).casefold() == "false"
            )
            if "transparency" in image.info:
                x, y, w, h = target
                alpha = image.crop((x, y, x + w, y + h)).convert("RGBA").getchannel("A")
                support &= np.asarray(alpha) == 255
            native_png = (image.format == "PNG" and image.mode == "RGB"
                          and "transparency" not in image.info and target == (0, 0, *image.size))
    return rgb, support, native_png, explicit_unknown


def _write_target(source, destination, rgb, *, native, full, support):
    if native and full:
        return source
    info = PngImagePlugin.PngInfo()
    if not full:
        info.add_text("fully_valid", "false")
        info.add_text("NoData_mask", str(support))
    Image.fromarray(rgb).save(destination, pnginfo=info)
    return destination


def _quality_issue(flags):
    # Keep the existing input_review stop conditions without loading its planner stack.
    if any(flag.endswith(".low_texture_or_constant") for flag in flags):
        return "insufficient_texture"
    for epoch in ("before", "after"):
        if ({f"{epoch}.low_laplacian_variance_screening", f"pair.{epoch}_has_lower_gradient_metrics"}
                <= set(flags)):
            return "suspected_sharpness_loss"
    if "pair.insufficient_texture_for_sharpness_interpretation" in flags:
        return "insufficient_texture"
    return "quality_advisory" if flags else None


async def _quality_flags(invoke, before_target, after_target, work):
    output = work / "m2"
    result = await _call(invoke, "rs_check_image_quality", before_target, after_target, output)
    metrics_path = _artifact(result, "quality_measurements", "quality_metrics.json", output)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    quality = result["diagnostics"]
    if (not isinstance(metrics, dict) or set(quality) != {"assessment", "threshold_profile", "heuristic_flags", "pair"}
            or any(metrics.get(k) != v for k, v in quality.items())
            or quality["threshold_profile"] != "uncalibrated_v1"
            or quality["assessment"] not in {"review", "metrics_only"}
            or not isinstance(quality["heuristic_flags"], list)
            or (quality["assessment"] == "review") != bool(quality["heuristic_flags"])):
        raise ValueError("M2 measurements disagree with the legacy quality contract")
    flags = quality["heuristic_flags"]
    return flags


async def inspect_inputs(invoke, *, before: Path, after: Path, target: tuple, work: Path,
                         allow_1024=False) -> dict:
    """Prepare one native target and assess its quality on verified pixel support.

    The caller locks both sources and selects the target. Grid metadata confirms
    coordinate compatibility. Scene alignment is a separate downstream check.
    Early business refusals have no target artifacts and no verified pixel count.
    """
    for path in (before, after, work):
        if not isinstance(path, Path) or not path.is_absolute() or path != path.resolve(strict=True):
            raise ValueError("Expected resolved absolute local paths")
    if not work.is_dir() or any(work.iterdir()) or not before.is_file() or not after.is_file():
        raise ValueError("Expected two files and an empty private work directory")
    if (not isinstance(target, tuple) or len(target) != 4 or any(type(v) is not int for v in target)
            or min(target[:2]) < 0 or min(target[2:]) <= 0):
        return _refuse("invalid_target")
    if before.suffix.lower() not in _FORMATS or after.suffix.lower() not in _FORMATS:
        return _refuse("unsupported_source_format")

    source_hashes = (_sha(before), _sha(after))
    for path in (before, after):
        issue = _source_view_issue(path)
        if issue:
            return _refuse(issue)
    grid = (await _call(invoke, "rs_inspect_pair_grid", before, after, work / "m1"))["diagnostics"]
    x, y, w, h = target
    with rasterio.open(before) as a, rasterio.open(after) as b:
        same_grid = (a.shape, a.crs, a.transform) == (b.shape, b.crs, b.transform)
        if (grid.get("same_grid_metadata") is not same_grid
                or grid.get("before") != _metadata(a) or grid.get("after") != _metadata(b)):
            raise ValueError("M1 grid record disagrees with the locked input metadata")
        if (_sha(before), _sha(after)) != source_hashes:
            raise ValueError("Source bytes changed during grid inspection")
        if not same_grid:
            return _refuse("grid_metadata_disagree")
        if x + w > a.width or y + h > a.height:
            return _refuse("target_out_of_bounds")
        if (w, h) != (256, 256) and not (allow_1024 and (w, h) == (1024, 1024)):
            return _refuse("requires_rgb256_target")
        if any(ds.colorinterp not in (_RGB, (*_RGB, ColorInterp.alpha))
               or set(ds.dtypes) != {"uint8"} for ds in (a, b)):
            return _refuse("requires_rgb8_source")
        before_rgb, a_mask, a_native, a_unknown = _read_window(a, target)
        after_rgb, b_mask, b_native, b_unknown = _read_window(b, target)
        target_transform = list(a.window_transform(Window(*target)))[:6]
    if a_unknown or b_unknown:
        return _refuse("explicit_support_unverified", quality="risk")

    support = work / "support.png"
    joint = a_mask & b_mask
    valid_pixels = int(np.count_nonzero(joint))
    full = valid_pixels == w * h
    Image.fromarray(joint.astype(np.uint8)).save(support)
    before_target = _write_target(before, work / "before.png", before_rgb,
                                  native=a_native, full=full, support=support)
    after_target = _write_target(after, work / "after.png", after_rgb,
                                 native=b_native, full=full, support=support)
    paths = (before_target, after_target, support)
    path_hashes = tuple(_sha(path) for path in paths)
    if full:
        if w == 256:
            flags = await _quality_flags(invoke, before_target, after_target, work)
        else:
            # M2 accepts 256-pixel inputs only. Check every native
            # subwindow and retain all flags, but send the untouched 1024 pair to M5.
            flags = []
            for row in range(0, h, 256):
                for col in range(0, w, 256):
                    part = work / f"quality-{row}-{col}"
                    part.mkdir()
                    paths256 = []
                    for name, rgb in (("before", before_rgb), ("after", after_rgb)):
                        path = part / f"{name}.png"
                        Image.fromarray(rgb[row:row+256, col:col+256]).save(path)
                        paths256.append(path)
                    flags.extend(await _quality_flags(invoke, *paths256, part))
    else:
        flags = None
    if (_sha(before), _sha(after)) != source_hashes or tuple(_sha(path) for path in paths) != path_hashes:
        raise ValueError("Source or target bytes changed during the probe")

    binding = dict(target=target, parent_crs=grid["before"]["crs"], target_transform=target_transform,
                   source_sha256=source_hashes, target_sha256=path_hashes)
    (work / "target_binding.json").write_text(json.dumps(binding, indent=2), encoding="utf-8")
    assessment = assess_pair_quality(flags, total_pixels=w * h, joint_valid_pixels=valid_pixels)
    reason = _quality_issue(flags) if full else assessment["reasons"][0]
    return dict(before=before_target, after=after_target, support=support, pixel_grid_checked=same_grid,
                quality=assessment["classification"],
                quality_usable=full and reason in (None, "quality_advisory"), flags=flags or [],
                reason=reason, valid_pixels=valid_pixels)
