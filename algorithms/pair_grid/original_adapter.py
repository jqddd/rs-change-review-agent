"""Adapt a same-grid GeoTIFF pair for the existing full-window M1 workflow."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import ColorInterp
from rasterio.windows import Window

from handoff import verify_tile, write_tile
from pair_grid import metadata, restore_mask, tile_pair, windows


SIZE = 256
RGB = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
RGBA = (*RGB, ColorInterp.alpha)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_pair(a, b):
    for ds in (a, b):
        if ds.driver != "GTiff" or ds.colorinterp not in (RGB, RGBA) or set(ds.dtypes) != {"uint8"}:
            raise ValueError("需要明确 RGB 或 RGBA 波段顺序的 uint8 GeoTIFF。")
        if ds.colorinterp == RGBA and ds.nodatavals[3] == 255:
            raise ValueError("alpha NoData 255 与不透明值 255 冲突，请提供明确有效区。")
        if not ds.crs or not all(map(math.isfinite, ds.transform[:6])) or not ds.transform.determinant:
            raise ValueError("需要两期原图的 CRS 和仿射网格。")
    if (a.shape, a.crs, a.transform) != (b.shape, b.crs, b.transform):
        raise ValueError("两期 CRS、仿射或尺寸不同，请先核对原图和配准。")


def preflight(before, after):
    """Inspect the original pair before allocating derived rasters or calling M2."""
    with rasterio.open(before) as a, rasterio.open(after) as b:
        validate_pair(a, b)
        tile_count = ((a.width + SIZE - 1) // SIZE) * ((a.height + SIZE - 1) // SIZE)
        return dict(grid=metadata(a), layout=["RGBA" if ds.count == 4 else "RGB" for ds in (a, b)],
                    potential_windows=tile_count,
                    full_size_windows=(a.width // SIZE) * (a.height // SIZE),
                    review_eligibility="requires_common_valid_mask",
                    estimate_scope="format_only")


def input_receipt(path, ds):
    src = Path(path).resolve()
    sidecars = [Path(p).resolve() for p in ds.files if Path(p).resolve() != src]
    return dict(path=str(src), sha256=sha256(src),
                sidecars={str(p): sha256(p) for p in sorted(sidecars)})


def read_window(ds, window):
    pixels = ds.read((1, 2, 3), window=window)
    valid = (ds.read_masks((1, 2, 3), window=window) != 0).all(axis=0)
    if ds.colorinterp == RGBA:
        valid &= ds.read(4, window=window) == 255
    for band, nodata in zip(pixels, ds.nodatavals[:3]):
        if nodata is not None:
            valid &= band != nodata
    return pixels, valid


def file_record(root, name):
    return dict(path=name, sha256=sha256(root / name))


def prepare(before, after, out):
    """Create RGB views, common validity, and a pinned existing M1 batch."""
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as work, rasterio.open(before) as a, rasterio.open(after) as b:
        validate_pair(a, b)
        original = [input_receipt(src, ds) for src, ds in ((before, a), (after, b))]
        folder = Path(work) / "adaptation"
        folder.mkdir()
        rgb = [folder / name for name in ("T1_RGB.tif", "T2_RGB.tif")]
        common_path = folder / "common_valid.tif"
        base = dict(driver="GTiff", width=a.width, height=a.height, dtype="uint8", crs=a.crs,
                    transform=a.transform, compress="deflate")
        original_windows = list(windows(a.width, a.height, SIZE))
        common_valid = 0
        eligible = []
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), ExitStack() as stack:
            views = [stack.enter_context(rasterio.open(path, "w", count=3, **base)) for path in rgb]
            common = stack.enter_context(rasterio.open(common_path, "w", count=1, **base))
            for view in views:
                view.colorinterp = RGB
            for tile in original_windows:
                w, h = tile["w"], tile["h"]
                window = Window(tile["x"], tile["y"], w, h)
                p1, v1 = read_window(a, window)
                p2, v2 = read_window(b, window)
                for view, pixels, valid in zip(views, (p1, p2), (v1, v2)):
                    view.write(pixels, window=window)
                    view.write_mask(valid, window=window)
                joint = v1 & v2
                common.write(joint.astype("uint8"), 1, window=window)
                n = int(joint.sum())
                tile.update(valid_pixels=n, padded=(w, h) != (SIZE, SIZE))
                common_valid += n
                if n == SIZE * SIZE:
                    eligible.append(tile["id"])
        if original != [input_receipt(src, ds) for src, ds in ((before, a), (after, b))]:
            raise ValueError("适配过程中原图或有效区旁车文件发生变化。")
        manifest_ref = None
        attachments = {}
        if common_valid:
            manifest_path = tile_pair(*rgb, folder / "tiles", size=SIZE)
            batch = json.loads(manifest_path.read_text(encoding="utf-8"))
            if batch["tiles"] != original_windows or batch["valid_pixels"] != common_valid:
                raise ValueError("M1 切窗有效区与原图共同有效区不一致。")
            with rasterio.open(common_path) as common:
                for tile in original_windows:
                    w, h = tile["w"], tile["h"]
                    expected = np.zeros((SIZE, SIZE), np.uint8)
                    expected[:h, :w] = common.read(1, window=Window(tile["x"], tile["y"], w, h))
                    with Image.open(manifest_path.parent / f"{tile['id']}_valid.png") as actual:
                        verify_tile(actual, batch["batch"], tile["id"], "valid")
                        if actual.mode != "L" or not np.array_equal(np.asarray(actual), expected):
                            raise ValueError(f"共同有效区与 M1 图块不一致：{tile['id']}")
            batch["sources"] = [str(out / path.name) for path in rgb]
            manifest_path.write_text(json.dumps(batch, ensure_ascii=False, indent=2), encoding="utf-8")
            manifest_ref = file_record(folder, "tiles/manifest.json")
            attachments = {p.relative_to(folder).as_posix(): sha256(p) for p in manifest_path.parent.glob("*.png")}
        count = len(eligible)
        evidence = dict(version=1, grid=metadata(a), periods=dict(T1=original[0], T2=original[1]),
                        common_valid=file_record(folder, common_path.name), common_valid_pixels=common_valid,
                        rgb=[file_record(folder, p.name) for p in rgb], manifest=manifest_ref,
                        window_files_sha256=attachments, windows=original_windows, eligible_windows=eligible,
                        eligible_pixels=count*SIZE**2, pending_valid_pixels=common_valid-count*SIZE**2,
                        minimum_review_calls=2*count, estimate_scope="format_only")
        receipt = folder / "adaptation.json"
        receipt.write_text(json.dumps(evidence, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        fingerprint = sha256(receipt)
        folder.rename(out)
    return {"receipt": str(out / receipt.name), "sha256": fingerprint}


def verify_prepared(receipt, expected_sha256):
    receipt = Path(receipt).resolve()
    if sha256(receipt) != expected_sha256:
        raise ValueError("适配清单指纹不符。")
    data = json.loads(receipt.read_text(encoding="utf-8"))
    anchored = [data["common_valid"], *data["rgb"]]
    if data["manifest"]:
        anchored.append(data["manifest"])
    for item in anchored:
        if sha256(receipt.parent / item["path"]) != item["sha256"]:
            raise ValueError("适配产物指纹不符。")
    for name, expected in data["window_files_sha256"].items():
        if sha256(receipt.parent / name) != expected:
            raise ValueError(f"M1 图块发生变化：{name}")
    return data


def restore(receipt, expected_sha256, verified_predictions, out):
    """Restore only eligible tiles whose inputs and geometry the caller verified."""
    data = verify_prepared(receipt, expected_sha256)
    if not verified_predictions or not set(verified_predictions) <= set(data["eligible_windows"]):
        raise ValueError("只可回填已独立核验且未填充、全有效窗口的预测。")
    manifest = Path(receipt).resolve().parent / data["manifest"]["path"]
    batch = json.loads(manifest.read_text(encoding="utf-8"))["batch"]
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        files = []
        for tile in data["windows"]:
            key = tile["id"]
            path = Path(tmp) / (key + ".png")
            if key in verified_predictions:
                with Image.open(verified_predictions[key]) as pred:
                    verify_tile(pred, batch, key, "prediction")
                    pixels = np.asarray(pred)
                    if pred.mode != "L" or pixels.shape != (SIZE, SIZE) or not np.isin(pixels, (0, 1)).all():
                        raise ValueError("需提交 M1 批次绑定的 0/1 预测。")
                    write_tile(path, pixels, batch, key, "prediction")
            else:
                write_tile(path, np.full((SIZE, SIZE), 255, np.uint8), batch, key, "skipped")
            files.append((key, path))
        staged = Path(tmp) / "restored.tif"
        restore_mask(manifest, files, staged)
        with rasterio.open(staged) as dst, rasterio.open(
                Path(receipt).resolve().parent / data["common_valid"]["path"]) as common:
            if (dst.shape, dst.crs, dst.transform, dst.count, dst.nodata) != (
                    common.shape, common.crs, common.transform, 1, 255):
                raise ValueError("回填结果偏离原图网格。")
            for t in data["windows"]:
                window = Window(t["x"], t["y"], t["w"], t["h"])
                expected = common.read(1, window=window) != 0 if t["id"] in verified_predictions else False
                if not (expected == (dst.read_masks(1, window=window) != 0)).all():
                    raise ValueError("回填有效区与已核验窗不一致。")
        verify_prepared(receipt, expected_sha256)
        if out.exists():
            raise FileExistsError(out)
        staged.rename(out)
    return str(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "prepare"))
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.action == "prepare" and args.out is None:
        parser.error("--out is required for prepare")
    result = (preflight(args.before, args.after) if args.action == "preflight"
              else prepare(args.before, args.after, args.out))
    print(json.dumps(result, ensure_ascii=False, indent=2))
