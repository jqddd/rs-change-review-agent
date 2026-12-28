"""Host-only native-grid checks, window handoff and verified spatial products."""
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import file_digest
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image
import rasterio
from rasterio.windows import Window
from shapely.errors import ShapelyError
from shapely.geometry import box, shape

from algorithms.change_statistics.report import measure
from algorithms.pair_grid.handoff import verify_tile, write_tile
from algorithms.pair_grid.pair_grid import restore_mask, tile_pair
from .scene_probe import _RGB, _source_view_issue


# No change to the original 256 / 512 model profiles or the historical selector.
SIZES = {"T01": (256, 1024), "T02": (256,), "T03": (256, 512),
         "T04": (512,), "T05": (256,), "T06": (512,)}
EXTRA = {
    "area_m2": (r"面积(?!的?(?:发生)?(?:变动|变化|转换|改变))|(?:统计|计算|估算|测量|多少).{0,12}面积|"
                r"面积.{0,8}(?:数值|多少|多大|统计|计算)|平方米|公顷|平方公里|亩|"
                r"\b(?:hectares?|m2|m²|(?:calculate|estimate|measure|report) (?:the )?(?:changed? )?area)\b"),
    "roi": r"指定区域|框选|选定区域|圈定的?(?:区域|范围|地块)|感兴趣区|选区内|\broi\b|region of interest",
    "comparison": (r"对比图|对照图|对比影像|(?:输出|提供|生成|给出|要看).{0,8}前后(?:对比|对照)|"
                   r"comparison (?:image|panel)|before.after panel"),
    "vectors": r"矢量(?!幅度|大小|模长)|geojson|\b(?:vectorize|vectors|vector (?:file|layer|output))\b",
    "zones": r"分区统计|按(?:区域|区县|行政区|分区|地块|村镇|街道)|各分区|\bzonal\b",
}
SEMANTIC = {"semantic_before": "uint8", "semantic_after": "uint8", "transition_label": "uint16"}


class InputNeeded(ValueError):
    """A finite error code and field names suitable for a host prompt."""

    def __init__(self, code, *fields):
        super().__init__(code)
        self.code, self.fields = code, list(fields)


def digest(path):
    with Path(path).open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def requested_metrics(text):
    from .scene_intent import positive_clauses
    clauses = positive_clauses(text)
    return {name for name, pattern in EXTRA.items() if any(
        re.search(pattern, clause, re.I) and not re.search(
            r"(?:无需|不要|不用|不必|不需要|不要求|不导出|不计算|不统计|without\b|do not\b).{0,16}(?:"
            + pattern + ")", clause, re.I) for clause in clauses)}


def _check_source(path):
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
        raise InputNeeded("unsupported_rgb_format", "before", "after")
    if any(Path(str(path) + s).exists() for s in (".msk", ".aux.xml", ".ovr", "w")) or any(
            path.with_suffix(s).exists() for s in (".wld", ".tab", ".tfw", ".pgw", ".jgw")):
        raise InputNeeded("unregistered_raster_sidecar", "embedded_grid")
    issue = _source_view_issue(path)
    if issue:
        raise InputNeeded(issue, "native_rgb")
    with Image.open(path) as image:
        if (image.info.get("fully_valid", "").lower() == "false" or "transparency" in image.info
                or any("nodata" in k.lower().replace("_", "") for k in image.info)):
            raise InputNeeded("unverified_rgb_support", "fully_valid_rgb")


def check_pair(before, after):
    """Inspect input metadata before allowing any conversion or windowing."""
    before, after = Path(before), Path(after)
    for path in (before, after):
        _check_source(path)
    with rasterio.open(before) as a, rasterio.open(after) as b:
        if (a.shape, a.crs, a.transform) != (b.shape, b.crs, b.transform):
            raise InputNeeded("grid_metadata_disagree", "aligned_pair")
        if any(ds.driver not in {"GTiff", "JPEG", "PNG"} or ds.colorinterp != _RGB
               or set(ds.dtypes) != {"uint8"} or ds.gcps[0] or ds.rpcs or len(ds.files) != 1 for ds in (a, b)):
            raise InputNeeded("requires_unambiguous_rgb8_grid", "native_rgb")
        t = a.transform
        if not all(math.isfinite(v) for v in t) or t.is_degenerate or (a.crs and t.is_identity):
            raise InputNeeded("ambiguous_transform", "embedded_grid")
        area = abs(t.determinant) * a.crs.linear_units_factor[1] ** 2 if a.crs and a.crs.is_projected else None
        if area is not None and not (math.isfinite(area) and area > 0):
            raise InputNeeded("invalid_pixel_area", "embedded_grid")
        return a.width, a.height, area


def _roi(cfg, width, height):
    if not isinstance(cfg, dict) or set(cfg) not in ({"bbox"}, {"geometry"}):
        raise InputNeeded("pixel_roi_required", "roi")
    try:
        if "bbox" in cfg:
            x, y, right, bottom = cfg["bbox"]
            if (not all(type(v) is int for v in cfg["bbox"]) or x >= right or y >= bottom):
                raise ValueError
            poly = box(x, y, right, bottom)
        else:
            poly = shape(cfg["geometry"])
        if (poly.is_empty or not poly.is_valid or poly.geom_type not in ("Polygon", "MultiPolygon")
                or not box(0, 0, width, height).covers(poly)):
            raise ValueError
    except (AttributeError, TypeError, ValueError, KeyError, IndexError, ShapelyError) as exc:
        raise InputNeeded("invalid_pixel_roi", "roi") from exc


def _zones(pin):
    if not isinstance(pin, dict) or pin.keys() != {"path", "sha256"}:
        raise InputNeeded("zone_boundaries_required", "zones")
    path = Path(pin["path"])
    if not path.is_absolute() or not path.is_file() or path.stat().st_size > 8 * 1024**2:
        raise InputNeeded("invalid_zone_file", "zones")
    data = path.read_bytes()
    from hashlib import sha256
    if sha256(data).hexdigest() != pin["sha256"]:
        raise InputNeeded("zone_digest_mismatch", "zones")
    try:
        collection = json.loads(data.decode("utf-8-sig"))
        features = collection["features"]
        if collection["type"] != "FeatureCollection" or "crs" in collection or not 1 <= len(features) <= 1000:
            raise ValueError
        names = set()
        for feature in features:
            name = feature["properties"]["name"]
            geometry = shape(feature["geometry"])
            x, y, right, bottom = geometry.bounds
            if (feature["type"] != "Feature" or not isinstance(name, str) or not name.strip() or name in names
                    or geometry.is_empty or not geometry.is_valid or geometry.geom_type not in ("Polygon", "MultiPolygon")
                    or not (-180 <= x < right <= 180 and -90 <= y < bottom <= 90)):
                raise ValueError
            names.add(name)
    except (AttributeError, KeyError, TypeError, ValueError, IndexError, ShapelyError) as exc:
        raise InputNeeded("invalid_wgs84_zones", "zones") from exc
    return data


def options_for(task, before, after, question="", options=None):
    """Normalize only host-approved options. No paths from natural-language text."""
    width, height, area = check_pair(before, after)
    opts = dict(options or {})
    if set(opts) - {"metrics", "tile_size", "pixel_area_m2", "roi", "region_id", "zones"}:
        raise InputNeeded("unknown_spatial_option", "products")
    default = 512 if task == "T03" and (width, height) == (512, 512) else SIZES[task][0]
    size = opts.get("tile_size", default)
    if type(size) is not int or size not in SIZES[task] or min(width, height) < size:
        raise InputNeeded("native_tile_size_required", "native_rgb", "tile_size")
    if math.ceil(width/size) * math.ceil(height/size) > 256 or width * height > 4096**2:
        raise InputNeeded("select_smaller_window", "aligned_pair")
    opts.pop("tile_size", None)
    return dict(metric_options(width, height, area, question, opts), tile_size=size)


def metric_options(width, height, area, question, opts):
    """Validate products on the actual output grid, including a registered cropped window."""
    opts = dict(opts)
    if set(opts) - {"metrics", "pixel_area_m2", "roi", "region_id", "zones"}:
        raise InputNeeded("unknown_spatial_option", "products")
    metrics = opts.get("metrics", [])
    if not isinstance(metrics, list) or not all(isinstance(key, str) for key in metrics):
        raise InputNeeded("invalid_metrics", "metrics")
    wanted = requested_metrics(question) | set(metrics) | {"pixels", "regions"}
    for k, metric in (("roi", "roi"), ("zones", "zones"), ("region_id", "comparison"),
                      ("pixel_area_m2", "area_m2")):
        if k in opts:
            wanted.add(metric)
    if wanted - EXTRA.keys() - {"pixels", "regions"}:
        raise InputNeeded("unsupported_spatial_output", "metrics")
    if "area_m2" in wanted:
        scale = opts.get("pixel_area_m2", area)
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
            raise InputNeeded("scale_required_for_area", "pixel_area_m2")
        if area is not None:
            if not math.isclose(scale, area, rel_tol=1e-6):
                raise InputNeeded("conflicting_area_scale", "pixel_area_m2")
            opts.pop("pixel_area_m2", None)
    if "roi" in wanted:
        _roi(opts.get("roi"), width, height)
    if "zones" in wanted:
        if area is None:
            raise InputNeeded("projected_grid_required_for_zones", "embedded_grid")
        _zones(opts.get("zones"))
    if "comparison" in wanted:
        number = opts.get("region_id", 1)
        if type(number) is not int or number < 1:
            raise InputNeeded("invalid_region_number", "region_id")
    return dict(opts, metrics=sorted(wanted))


@dataclass
class NativePair:
    root: Path
    manifest: Path
    grid: dict
    tiles: list
    size: int
    batch: str
    sources: tuple
    pins: dict

    @classmethod
    def prepare(cls, root, before, after, size):
        """Take a full-size context at each edge. Each output pixel has exactly one owner."""
        before, after = Path(before), Path(after)
        root = Path(root)
        pins = {p: digest(p) for p in (before, after)}
        folder = root / "tiles"
        manifest = tile_pair(before, after, folder, size=size, pixel_aligned=True)
        pins[manifest] = digest(manifest)
        meta = json.loads(manifest.read_bytes())
        with rasterio.open(before) as a, rasterio.open(after) as b:
            for t in meta["tiles"]:
                key = t["id"]
                pins[folder / f"{key}_valid.png"] = digest(folder / f"{key}_valid.png")
                # Only the bottom/right fringe needs extra real context.
                dx, dy = size - t["w"], size - t["h"]
                t["crop"] = [dx, dy]
                window = Window(t["x"] - dx, t["y"] - dy, size, size)
                t["eligible"] = True
                for role, ds in (("A", a), ("B", b)):
                    full = bool((ds.read_masks(window=window) == 255).all())
                    t["eligible"] &= full
                    p = folder / f"{key}_{role}.png"
                    if t["padded"]:
                        p = folder / f"{key}_context_{role}.png"
                        rgb = ds.read(window=window).transpose(1, 2, 0)
                        write_tile(p, rgb, meta["batch"], key, role, fully_valid=full)
                    with Image.open(p) as image:
                        verify_tile(image, meta["batch"], key, role)
                    t[role] = p
                    pins[p] = digest(p)
        return cls(root, manifest, meta["grid"], meta["tiles"], size, meta["batch"], (before, after), pins)

    def check(self):
        if any(digest(p) != expected for p, expected in self.pins.items()):
            raise ValueError("Input or window handoff changed")

    def restore(self, outputs, folder, task):
        """Recheck every source and artifact, including semantic transitions, before stitching."""
        self.check()
        predicted = []
        expected = {t["id"] for t in self.tiles if t["eligible"]}
        if set(outputs) != expected:
            raise ValueError("Incomplete prediction coverage")
        files = {"mask_label": folder / "mask.tif"}
        with ExitStack() as stack:
            extra = {}
            if task == "T04":
                for name, dtype in SEMANTIC.items():
                    files[name] = folder / (name + ".tif")
                    extra[name] = stack.enter_context(rasterio.open(
                        files[name], "w", driver="GTiff", dtype=dtype, count=1, nodata=np.iinfo(dtype).max,
                        width=self.grid["width"], height=self.grid["height"], crs=self.grid["crs"],
                        transform=rasterio.Affine(*self.grid["transform"])))
            for tile in self.tiles:
                key = tile["id"]
                h, w = tile["h"], tile["w"]
                x, y = tile["crop"]
                buf = np.full((self.size, self.size), 255, np.uint8)
                cropped = {}
                for name in ("mask_label", *extra):
                    if not tile["eligible"]:
                        continue
                    path, expected_sha = outputs[key][name]
                    if digest(path) != expected_sha:
                        raise ValueError("Prediction bytes changed")
                    with Image.open(path) as image:
                        data = np.asarray(image)
                        # Pillow versions prior to 11 may decode a 16-bit PNG in signed mode I.
                        if (name == "transition_label" and image.mode == "I"
                                and data.min() >= 0 and data.max() < 65535):
                            data = data.astype("uint16")
                        if (image.format != "PNG" or data.shape != buf.shape or
                                data.dtype != np.dtype(SEMANTIC.get(name, "uint8"))
                                or (name != "transition_label" and image.mode != "L")):
                            raise ValueError("Invalid label raster")
                        cropped[name] = data[y:y+h, x:x+w].copy()
                if cropped:
                    if not np.isin(cropped["mask_label"], [0, 1]).all():
                        raise ValueError("Non-binary change label")
                    buf[:h, :w] = cropped["mask_label"]
                    if extra:
                        _check_transitions(cropped)
                for name, dst in extra.items():
                    values = cropped.get(name)
                    if values is None:
                        values = np.full((h, w), dst.nodata, SEMANTIC[name])
                    dst.write(values, 1, window=Window(tile["x"], tile["y"], w, h))
                path = self.manifest.parent / (key + "_prediction.png")
                write_tile(path, buf, self.batch, key, "prediction" if cropped else "skipped")
                predicted.append((key, path))
        restore_mask(self.manifest, predicted, files["mask_label"])
        return files


def _check_transitions(arrays):
    before, after = arrays["semantic_before"], arrays["semantic_after"]
    changed = arrays["mask_label"] == 1
    code = before.astype("uint16") * 256 + after
    code[~changed | (before == 0) | (after == 0)] = 0
    if ((before[~changed] != 0).any() or (after[~changed] != 0).any()
            or not np.array_equal(code, arrays["transition_label"])):
        raise ValueError("Semantic labels and transition codes disagree")


def _json(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, ensure_ascii=False, allow_nan=False, indent=2)


def _building_report(pair, files, report, summary, model):
    """Recompute counts on the restored grid. Summing window components would double count seams."""
    from scipy.ndimage import label
    from .scene_overlay import OVERLAY_LEGEND, render_change_overlay
    from .scene_session import _SMALL_REGION_LIMIT

    folder = files["mask_label"].parent
    with rasterio.open(files["mask_label"]) as src:
        mask = src.read(1)
    valid = (mask != 255).astype("uint8")
    labels, _ = label(mask == 1, structure=np.ones((3, 3), dtype="uint8"))
    sizes = np.bincount(labels.ravel())[1:]
    del labels
    if (int(sizes.sum()) != summary["changed_pixels"] or
            int((sizes >= summary["region_min_pixels"]).sum()) != summary["region_count"]):
        raise ValueError("Restored region statistics do not match the building mask")
    small = sizes[sizes < _SMALL_REGION_LIMIT]
    summary.update(small_region_count=int(small.size), small_region_pixels=int(small.sum()))
    files.update(support=folder / "support.png", overlay=folder / "overlay.png", report=folder / "report.md")
    Image.fromarray(valid).save(files["support"])
    render_change_overlay(pair.sources[1], mask.tobytes(), valid.tobytes(), files["overlay"])
    description = "按原始网格估算，未独立核验配准。连通区域数不等同于建筑数量。"
    if not model["same_domain"]:
        description += "本次跨域使用模型，未验证其在该数据来源上的精度。"
    if model["quality_warning"]:
        description += "部分影像清晰度或纹理存在风险，可能误报或漏报。"
    report.update(model, outcome="estimate", qualification=description,
                  overlay={"path": "overlay.png", "legend": OVERLAY_LEGEND, "display_only": True},
                  support={"path": "support.png", "valid": 1})
    files["report"].write_text(
        f"# 建筑变化报告\n\n![后期影像变化叠加图](overlay.png)\n\n"
        f"{OVERLAY_LEGEND['change']}。此图仅供展示。{description}\n\n"
        f"模型 {model['backend']} 在 {summary['valid_pixels']} 个有效像素中检出 "
        f"{summary['changed_pixels']} 个变化像素，占 {summary['change_ratio']:.2%}。"
        f"至少含 {summary['region_min_pixels']} 个像素的变化连通区域有 {summary['region_count']} 个。"
        f"掩膜保留了 {small.size} 个少于 {_SMALL_REGION_LIMIT} 像素的小斑块，共 {small.sum()} 个像素。\n\n"
        "[原网格掩膜](mask.tif) · [有效区](support.png) · [统计详情](report.json)\n", encoding="utf-8")


def derived_products(folder, files, mask_path, sources, options, expected_pixels, total_pixels):
    """Measure a verified binary mask. The report never contains host paths."""
    source = {"scheme": "binary_change", "mask": str(mask_path)}
    for key in ("pixel_area_m2", "roi"):
        if key in options:
            source[key] = options[key]
    if "comparison" in options["metrics"]:
        source["comparison"] = dict(before=str(sources[0]), after=str(sources[1]),
                                    region_id=options.get("region_id", 1))
    if "zones" in options:
        zones = folder.parent / "approved-zones.geojson"
        with zones.open("xb") as stream:
            stream.write(_zones(options["zones"]))
        source["zones"] = str(zones)
    report = measure("change", options["metrics"], source, folder)
    report["mask"] = mask_path.name
    missing = []
    for key in options["metrics"]:
        metric = report.get(key)
        if metric is None or (isinstance(metric, dict) and metric.get("status", "ok") != "ok"):
            missing.append(key)
            continue
        if key in ("vectors", "comparison"):
            path = Path(metric["path"]).resolve(strict=True)
            if path.parent != folder.resolve() or not path.is_file() or not path.stat().st_size:
                raise ValueError("Derived artifact outside the staging folder")
            if key == "comparison":
                with Image.open(path) as image:
                    image.verify()
            elif len(json.loads(path.read_bytes())["features"]) != report["regions"]["count"]:
                raise ValueError("Vector and region count mismatch")
            files[key] = path
            metric["path"] = path.name
    pixels, regions = report["pixels"], report["regions"]
    if pixels["valid"] != expected_pixels:
        raise ValueError("Unexpected valid coverage")
    summary = {"changed_pixels": pixels["changed"], "valid_pixels": pixels["valid"],
               "change_ratio": pixels["share"],
               "total_pixels": total_pixels,
               "region_count": regions["count"], "region_min_pixels": regions["min_pixels"],
               "estimate_only": True, "geometry_verified": False}
    if "area_m2" in report and "area_m2" not in missing:
        summary["area_m2"] = report["area_m2"]["value"]
        summary["pixel_area_m2"] = report["area_m2"]["pixel_area"]
    if "roi" in report and "roi" not in missing:
        roi = report["roi"]
        if not roi["valid"]:
            missing.append("roi")
        summary.update(roi_changed_pixels=roi["changed"], roi_valid_pixels=roi["valid"])
        if "area_m2" in summary:
            roi["area_m2"] = summary["roi_area_m2"] = roi["changed"] * summary["pixel_area_m2"]
    if "zones" in report and "zones" not in missing:
        summary["zone_count"] = len(report["zones"])
        if any(z["valid_m2"] <= 0 for z in report["zones"]):
            missing.append("zones")
    if "vectors" in files:
        summary["vector_coordinates"] = report["vectors"]["coordinates"]
    if "comparison" in files:
        summary["comparison_region_id"] = report["comparison"]["region_id"]
    return report, summary, missing


def publish(pair, outputs, task, options, *, review=False, building=None):
    """Publish a single verified product set. Retain incomplete outputs privately."""
    folder = pair.root / "pending-products"
    folder.mkdir(mode=0o700)
    files = pair.restore(outputs, folder, task)
    if not outputs:
        return {"status": "needs_review", "reason_code": "no_supported_window"}
    expected = sum(t["w"] * t["h"] for t in pair.tiles if t["eligible"])
    report, summary, missing = derived_products(
        folder, files, files["mask_label"], pair.sources, options, expected, pair.grid["width"] * pair.grid["height"])
    summary.update(tile_count=len(pair.tiles), covered_tiles=len(outputs))
    reason = None
    if summary["valid_pixels"] != summary["total_pixels"]:
        reason = "incomplete_window_coverage"
    elif review:
        reason = "uniform_prediction"
    elif missing:
        reason = "requested_products_incomplete"
    report.update(task_id=task, estimate_only=True, geometry_verified=False, nodata=255,
                  coverage=summary, missing=missing, status="needs_review" if reason else "ok",
                  windows=[{k: t[k] for k in ("id", "x", "y", "w", "h", "crop", "eligible")} for t in pair.tiles])
    if building is not None and not reason:
        _building_report(pair, files, report, summary, building)
    files["statistics"] = folder / "report.json"
    _json(files["statistics"], report)
    pair.check()
    if reason:
        return {"status": "needs_review", "reason_code": reason, "missing": missing,
                "valid_pixels": summary["valid_pixels"], "total_pixels": summary["total_pixels"]}
    return commit_products(folder, files, summary)


def commit_products(folder, files, summary):
    """Only one checked product set can be published for this request."""
    hashes = {kind: {"name": p.name, "sha256": digest(p)} for kind, p in files.items()}
    _json(folder / "products.json", hashes)
    final = folder.parent / "customer-delivery"
    if final.exists() or final.is_symlink():
        raise ValueError("Publication already exists")
    folder.rename(final)
    try:
        artifacts = {k: str(final / pin["name"]) for k, pin in hashes.items()}
        verified = []
        for kind, path in artifacts.items():
            p = Path(path)
            if p.is_symlink() or p.resolve().parent != final or digest(p) != hashes[kind]["sha256"]:
                raise ValueError("Published artifact verification failed")
            verified.append({"path": path, "kind": kind, "sha256": hashes[kind]["sha256"],
                             "size_bytes": p.stat().st_size})
    except Exception:
        final.rename(folder)
        raise
    return {"status": "delivered", "summary": summary, "artifacts": artifacts, "verified_artifacts": verified}


def visible_metrics(values):
    """Expose a strict numeric subset, never local paths, geometry or uploaded names."""
    public = {}
    for field in ("changed_pixels", "valid_pixels", "total_pixels", "region_count", "region_min_pixels",
                  "tile_count", "covered_tiles", "roi_changed_pixels", "roi_valid_pixels", "zone_count",
                  "comparison_region_id", "small_region_count", "small_region_pixels"):
        n = values.get(field)
        if type(n) is int and 0 <= n < 10**15:
            public[field] = n
    for field in ("pixel_area_m2", "area_m2", "roi_area_m2", "change_ratio"):
        n = values.get(field)
        if type(n) in (float, int) and math.isfinite(n) and n >= 0:
            public[field] = n
    if values.get("vector_coordinates") in ("pixel_xy", "WGS84"):
        public["vector_coordinates"] = values["vector_coordinates"]
    return {**public, "estimate_only": True, "geometry_verified": False}


def resolve_options(task, before, after, requested):
    """Preserve the single native PNG/JPEG path when no extra products are wanted."""
    options = options_for(task, before, after, options=requested)
    if set(options["metrics"]) == {"pixels", "regions"} and all(
            p.suffix.lower() in (".png", ".jpg", ".jpeg") for p in (before, after)):
        with Image.open(before) as im:
            if im.size == (options["tile_size"],) * 2:
                return None
    return options


def run_native(bridge, inputs, plan, options, public, check):
    """Discover once, then run the existing approved selector and detector for each full context."""
    pair = NativePair.prepare(bridge.run_dir, inputs["before"], inputs["after"], options["tile_size"])
    if len(pair.tiles) == 1:
        return _run_windows(pair, bridge, plan, options, public, check)
    with bridge.serial_windows():
        return _run_windows(pair, bridge, plan, options, public, check)


def _run_windows(pair, bridge, plan, options, public, check):
    from copy import copy
    from .adaptive import run_adaptive
    from .scene_legacy import _public_result

    root = bridge.run_dir
    outputs, tools = {}, set()
    trace = {"intent": plan, "estimate_only": True, "geometry_verified": False, "windows": [],
             "calls": 0, "deliveries": [], "decisions": [], "status": "failed", "reason": "unverified"}
    review = False
    for tile in pair.tiles:
        check()
        if not tile["eligible"]:
            trace["windows"].append({"id": tile["id"], "status": "skipped", "reason": "incomplete_support"})
            continue
        unit = copy(bridge)
        unit.run_dir = root / tile["id"]
        unit.run_dir.mkdir()
        unit.invocations = []
        for role in ("A", "B"):
            if digest(tile[role]) != pair.pins[tile[role]]:
                raise ValueError("Bound window changed")
        item = run_adaptive(unit, None, "", before=tile["A"], after=tile["B"], intent=plan,
                            guided=True, confirm_alignment=True)
        bridge.invocations.extend(unit.invocations)
        trace["calls"] += item["calls"]
        trace["decisions"].extend(item["decisions"])
        trace["windows"].append({"id": tile["id"], "status": item["status"], "reason": item["reason"],
                                 "trace": f"{tile['id']}/adaptive_result.json"})
        check()
        if item["status"] == "needs_review" and item["reason"] == "uniform_prediction":
            review = True
        elif item["status"] != "completed":
            trace.update(status=item["status"], reason=item["reason"])
            _json(root / "adaptive_result.json", trace)
            _json(root / "invocations.json", bridge.invocations)
            result = _public_result(public, item, bridge.tools.keys(), unit.invocations)
            return dict(result, tool_calls=trace["calls"], delivery_count=0)
        delivery, = item["deliveries"]
        tools.add(delivery["tool"])
        evidence = {a["path"]: a["sha256"] for a in unit.invocations[-1]["verified_artifacts"]}
        outputs[tile["id"]] = {kind: (p, evidence[p]) for kind, p in delivery["artifacts"].items()}
    _json(root / "invocations.json", bridge.invocations)
    check()
    if len(tools) > 1:
        trace.update(status="needs_review", reason="inconsistent_window_detectors")
        _json(root / "adaptive_result.json", trace)
        return dict(public, status=trace["status"], reason_code=trace["reason"], tool_calls=trace["calls"])
    product = publish(pair, outputs, plan["task"], options, review=review)
    check()
    public.update(tool_calls=trace["calls"], estimate_only=True, geometry_verified=False)
    if product["status"] != "delivered":
        trace.update(status=product["status"], reason=product["reason_code"])
        public.update(product)
    else:
        trace.update(status="completed", reason="required_artifacts_verified", verified_artifacts=product["verified_artifacts"],
                     spatial=product["summary"], deliveries=[{"tool": next(iter(tools)),
                                                              "artifacts": product["artifacts"]}])
        public.update(status="delivered", reason_code=trace["reason"], delivery_count=1,
                      products=sorted(options["metrics"]), **visible_metrics(product["summary"]))
    _json(root / "adaptive_result.json", trace)
    return public
