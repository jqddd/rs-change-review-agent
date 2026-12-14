"""Prepare and score BBUNet using public L2A scenes, DEM and GBMT-SLID annotations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import RawIOBase
from pathlib import Path
import os
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine, array_bounds
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds

from evaluation.core import aggregate, counts, read_json, sha256_file, write_json

DATA = ROOT / "RS-Dataset" / "GBMT-SLID"
EVENTS = {"Emilia": "2023-05-01", "Burundi": "2019-12-04"}
POLICY = ROOT / "configs" / "policies" / "bbunet_research_v1.json"
ASSETS = dict(zip(("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"),
                  ("coastal", "blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "nir08", "nir09",
                   "swir16", "swir22")))
SIZE, STUDY_SIZE, MIN_COVERAGE = 256, 1024, 0.5


class RangeAsset:
    """Seekable read-only asset adapter for GDAL on the workspace's HTTP transport."""

    def __init__(self, url):
        import requests
        from requests.adapters import HTTPAdapter
        from urllib3.util import Retry

        if url.startswith("s3://"):
            bucket, key = url[5:].split("/", 1)
            url = f"https://{bucket}.s3.amazonaws.com/{key}"
        if not url.startswith("https://") or not url.endswith(".tif"):
            raise ValueError("Expected a public HTTPS COG asset")
        self.url = url
        self.session = requests.Session()
        self.session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=3, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504),
        )))
        try:
            with self.session.get(url, headers={"Range": "bytes=0-0"}, timeout=(10, 30)) as response:
                response.raise_for_status()
                header = response.headers.get("Content-Range", "")
                if response.status_code != 206 or not header.startswith("bytes 0-0/") or len(response.content) != 1:
                    raise RuntimeError(f"Asset requires HTTP range support: {url}")
                self.size = int(header.split("/")[-1])
                self.etag = response.headers.get("ETag")
        except Exception:
            self.session.close()
            raise
        self.get = lru_cache(maxsize=64)(self._range)

    def _range(self, start):
        end = min(start + 2**18, self.size) - 1
        r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=(12, 40))
        r.raise_for_status()
        if (r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end}/{self.size}"
                or len(r.content) != end - start + 1 or (self.etag and r.headers.get("ETag") != self.etag)):
            raise RuntimeError("Unexpected, incomplete or changed remote asset range")
        return r.content

    def close(self):
        self.get.cache_clear()
        self.session.close()


class RangeHandle(RawIOBase):
    def __init__(self, asset):
        super().__init__()
        self.asset = asset
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.asset.size)[whence] + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, size=-1):
        amount = min(size, self.asset.size - self.pos) if size >= 0 else self.asset.size - self.pos
        if not 0 <= amount <= 32 * 2**20:
            if amount < 0:
                return b""
            raise ValueError("Requested COG read exceeds the bounded window budget")
        chunks = []
        while amount:
            start = (self.pos // 2**18) * 2**18
            block = self.asset.get(start)
            offset = self.pos - start
            chunk = block[offset:offset+amount]
            chunks.append(chunk)
            self.pos += len(chunk)
            amount -= len(chunk)
        return b"".join(chunks)

def read_asset(asset, grid, method):
    remote = RangeAsset(asset["href"])
    source_name = f"{uuid4().hex}.tif"

    def opener(path, mode="rb"):
        if Path(path).name != source_name:
            raise FileNotFoundError(path)
        return RangeHandle(remote)

    try:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
            with rasterio.open(source_name, opener=opener) as ds:
                bounds = array_bounds(grid["height"], grid["width"], grid["transform"])
                extent = transform_bounds(grid["crs"], ds.crs, *bounds, densify_pts=21)
                request = from_bounds(*extent, ds.transform)
                left, top = max(0, int(np.floor(request.col_off)) - 3), max(0, int(np.floor(request.row_off)) - 3)
                right = min(ds.width, int(np.ceil(request.col_off + request.width)) + 3)
                bottom = min(ds.height, int(np.ceil(request.row_off + request.height)) + 3)
                output = np.full((grid["height"], grid["width"]), np.nan, dtype=np.float32)
                if right <= left or bottom <= top:
                    return output
                win = Window(left, top, right-left, bottom-top)
                raw = ds.read(1, window=win, masked=True).astype(np.float32).filled(np.nan)
                reproject(raw, output, src_transform=ds.window_transform(win), src_crs=ds.crs, src_nodata=np.nan,
                          dst_transform=grid["transform"], dst_crs=grid["crs"], dst_nodata=np.nan, resampling=method)
                return output
    finally:
        remote.close()


def save_tiff(path, values, grid, nodata=None, bands=None):
    array = np.asarray(values)
    if array.ndim == 2:
        array = array[None]
    with rasterio.open(path, "w", driver="GTiff", **grid, count=len(array),
                       dtype=array.dtype, nodata=nodata, compress="deflate") as ds:
        ds.write(array)
        for index, band in enumerate(bands or (), 1):
            ds.set_band_description(index, band)


def study_window(reference):
    if reference.width < STUDY_SIZE or reference.height < STUDY_SIZE:
        raise ValueError("Published reference is smaller than the study window")
    left = (reference.width - STUDY_SIZE) // 2
    top = (reference.height - STUDY_SIZE) // 2
    return Window(left, top, STUDY_SIZE, STUDY_SIZE)


def qualified_observations(event, phase, grid, scene_id):
    candidates = read_json(DATA / f"{event}-{phase}-stac.json")["features"]
    if scene_id:
        candidates = [item for item in candidates if item["id"] == scene_id]
    left, bottom, right, top = array_bounds(grid["height"], grid["width"], grid["transform"])

    def overlap(item):
        asset = item["assets"]["scl"]
        bounds = array_bounds(*asset["proj:shape"], Affine(*asset["proj:transform"][:6]))
        a, b, c, d = transform_bounds(f"EPSG:{item['properties']['proj:epsg']}", grid["crs"], *bounds)
        area = max(0., min(right, c) - max(left, a)) * max(0., min(top, d) - max(bottom, b))
        return area / ((right - left) * (top - bottom))

    candidates = [(item, overlap(item)) for item in candidates]
    candidates = sorted(((item, fraction) for item, fraction in candidates if fraction > 0),
                        key=lambda x: (-int(x[1] >= .95), x[0]["properties"].get("eo:cloud_cover", 100), x[0]["id"]))[:8]
    selections = []
    for item, _ in candidates:
        scl = read_asset(item["assets"]["scl"], grid, Resampling.nearest)
        clean = np.isin(scl, (4, 5, 6))
        coverage = float(clean.mean())
        selections.append((item, clean))
        print(event, phase, item["id"], round(coverage, 3), flush=True)
        if coverage >= .98:
            break
    if not selections:
        raise ValueError(f"No metadata-covered observations for {event}/{phase}")
    return selections


def optical(item, grid):
    def layer(name):
        asset = item["assets"][ASSETS[name]]
        metadata = asset["raster:bands"][0]
        scale, offset = metadata["scale"], metadata["offset"]
        if not np.isfinite([scale, offset]).all() or not 0 < scale <= 1:
            raise ValueError("Invalid STAC radiometric calibration")
        raw = read_asset(asset, grid, Resampling.bilinear)
        value = raw * scale + offset
        print(item["id"], name, flush=True)
        return value
    with ThreadPoolExecutor(max_workers=4) as pool:
        return np.stack(list(pool.map(layer, ASSETS)))


def prepare(event, scene_ids):
    mask_path = DATA / "Masks" / f"{event}.tif"
    directory = DATA / f"bbunet-{event.lower()}"
    directory.mkdir(parents=True, exist_ok=True)
    with rasterio.open(mask_path) as reference:
        roi = study_window(reference)
        label = reference.read(1, window=roi, masked=True)
        if label.shape != (STUDY_SIZE, STUDY_SIZE) or not np.isin(label.compressed(), (0, 255)).all():
            raise ValueError("Unexpected GBMT-SLID study reference shape or encoding")
        grid = dict(height=STUDY_SIZE, width=STUDY_SIZE, crs=reference.crs, transform=reference.window_transform(roi))
    before, after = (qualified_observations(event, phase, grid, scene_id)
                     for phase, scene_id in zip(("pre", "post"), scene_ids))
    pair = max(((a, b) for a in before for b in after),
               key=lambda x: int(np.count_nonzero(x[0][1] & x[1][1])))
    qualified = dict(zip(("pre", "post"), pair))
    print(event, "selected", [item["id"] for item, _ in pair], flush=True)
    dem_items = read_json(DATA / f"{event}-dem-stac.json")["features"]
    if len(dem_items) != 1:
        raise ValueError("Study region requires one DEM tile")
    dem_asset = dem_items[0]["assets"]["data"]
    dem = read_asset(dem_asset, grid, Resampling.bilinear)
    south, east = np.gradient(dem, 10., 10.)
    slope = np.degrees(np.arctan(np.hypot(east, south)))
    aspect = np.degrees(np.arctan2(-east, south)) % 360
    terrain = np.stack((dem, slope, aspect)).astype(np.float32)
    terrain_ok = np.isfinite(terrain).all(axis=0) & (slope > 0)
    scene = {phase: optical(item, grid) for phase, (item, _) in qualified.items()}
    for phase in ("pre", "post"):
        item, quality = qualified[phase]
        quality &= np.isfinite(scene[phase]).all(axis=0)
    joint = qualified["pre"][1] & qualified["post"][1] & terrain_ok

    def layer_specs(path, units, names=None):
        return [dict(path=str(path), band=index, unit=unit, scale=1., offset=0.,
                     **({"band_name": names[index-1]} if names else {}))
                for index, unit in enumerate(units, 1)]

    tiles = []
    for top in range(0, STUDY_SIZE, SIZE):
        for left in range(0, STUDY_SIZE, SIZE):
            y, x = slice(top, top + SIZE), slice(left, left + SIZE)
            sl = y, x
            if joint[sl].mean() < MIN_COVERAGE:
                continue
            path = directory / f"tile-{top}-{left}"
            path.mkdir(exist_ok=True)
            tile_grid = {**grid, "width": SIZE, "height": SIZE,
                         "transform": rasterio.windows.transform(Window(left, top, SIZE, SIZE), grid["transform"])}
            terrain_path, terrain_mask = path / "terrain.tif", path / "terrain-valid.tif"
            save_tiff(terrain_path, np.where(terrain_ok[sl], terrain[:, y, x], -9999), tile_grid, -9999)
            save_tiff(terrain_mask, terrain_ok[sl].astype(np.uint8), tile_grid)
            source = {"kind": "public_event", "event": event, "inventory": "https://zenodo.org/records/17853584",
                      "stac_ids": {phase: item["id"] for phase, (item, _) in qualified.items()}, "dem": dem_asset["href"]}
            case = {"schema_version": "0.1", "task": "new_landslide_bbunet", "sensor": "Sentinel-2",
                    "event_date": EVENTS[event], "source": source, "policy_path": str(POLICY),
                    "terrain": {"valid_mask": str(terrain_mask), "aspect_encoding": "degrees_clockwise_from_north",
                                **dict(zip(("elevation", "slope", "aspect"), layer_specs(terrain_path, ("metre", "degree", "degree"))))}}
            for phase, target in (("pre", "before"), ("post", "after")):
                item, quality = qualified[phase]
                spectral, qa = path / f"{phase}.tif", path / f"{phase}-valid.tif"
                values = scene[phase][:, y, x]
                save_tiff(spectral, np.where(quality[sl], values, -9999), tile_grid, -9999, list(ASSETS))
                save_tiff(qa, quality[sl].astype(np.uint8), tile_grid)
                case[target] = {"date": item["properties"]["datetime"][:10], "processing_level": "L2A", "valid_mask": str(qa),
                                "bands": layer_specs(spectral, ["surface_reflectance"] * len(ASSETS), list(ASSETS))}
            reference_out = path / "label.tif"
            observed = ~np.ma.getmaskarray(label[sl])
            save_tiff(reference_out, np.where(observed, label[sl].filled(0) == 255, 255).astype(np.uint8), tile_grid, 255)
            manifest = path / "manifest.json"
            write_json(manifest, case)
            tiles.append({"tile": [top,left], "input": str(manifest), "input_sha256": sha256_file(manifest),
                          "label": str(reference_out), "label_sha256": sha256_file(reference_out)})
    if not tiles:
        raise ValueError(f"{event} has no jointly observable tiles meeting the declared coverage requirement")
    scenes = {phase: item for phase, (item, _) in qualified.items()}
    write_json(directory / "evaluation.json", {"event": event, "tiles": tiles, "reference_sha256": sha256_file(mask_path),
               "reference_source": "https://zenodo.org/records/17853584", "stac": scenes, "dem_asset": dem_asset,
               "preparation": "Centered 1024 window on the published 10m label grid. SCL 4/5/6. Bilinear spectral/DSM, nearest SCL. Slope/aspect from centered finite differences on the projected DSM.",
               "scene_selection": ("Explicitly specified archived scene pair." if all(scene_ids) else
                                   "Maximized joint SCL coverage among candidates ranked by geographic coverage and scene cloud cover."),
               "minimum_joint_valid_fraction": MIN_COVERAGE})
    print(directory / "evaluation.json", flush=True)


def evaluate(events, device):
    from algorithms.bbunet.inference import run_manifest

    os.environ["RS_DEVICE"] = device
    out = ROOT / "reports" / "labelled-task-coverage" / f"gbmt-bbunet-{uuid4().hex[:8]}"
    scores, sources = {}, {}
    for event in events:
        index = DATA / f"bbunet-{event.lower()}" / "evaluation.json"
        manifest = read_json(index)
        reference_path = DATA / "Masks" / f"{event}.tif"
        if sha256_file(reference_path) != manifest["reference_sha256"]:
            raise ValueError("Published reference changed after preparation")
        with rasterio.open(reference_path) as reference:
            study = reference.read(1, window=study_window(reference), masked=True)
            study_pixels = int(study.count())
            study_positive = int((study.compressed() == 255).sum())
        sources[event] = {"path": str(index), "sha256": sha256_file(index)}
        rows = []
        for tile in manifest["tiles"]:
            if sha256_file(tile["input"]) != tile["input_sha256"] or sha256_file(tile["label"]) != tile["label_sha256"]:
                raise ValueError("Prepared study inputs changed")
            result = run_manifest(tile["input"], str(out))
            mask = next(a["path"] for a in result["artifacts"] if a["kind"] == "mask_label")
            with rasterio.open(mask) as predicted, rasterio.open(tile["label"]) as truth:
                if (predicted.shape, predicted.crs, predicted.transform) != (truth.shape, truth.crs, truth.transform):
                    raise ValueError("Model result and reference grids differ")
                p, t = predicted.read(1), truth.read(1)
                if not np.isin(p, (0, 1, 255)).all() or not np.isin(t, (0, 1, 255)).all():
                    raise ValueError("Unexpected label or prediction encoding")
                reference = t != 255
                valid = (p != 255) & reference
                rows.append({"tile": tile["tile"], "result": next(a["path"] for a in result["artifacts"] if a["kind"] == "run_record"),
                             "reference_pixels": int(reference.sum()), "scored_pixels": int(valid.sum()),
                             "excluded_positive_pixels": int((~valid & (t == 1)).sum()), **counts(p[valid] == 1, t[valid] == 1)})
        scored_pixels = sum(row["scored_pixels"] for row in rows)
        if not scored_pixels:
            raise ValueError(f"No pixels with a valid prediction and reference for {event}")
        overall = aggregate(rows)
        scores[event] = {"scores": overall,
                         "valid_fraction": scored_pixels / sum(r["reference_pixels"] for r in rows),
                         "study_pixels": study_pixels, "study_positive_pixels": study_positive,
                         "study_valid_fraction": scored_pixels / study_pixels,
                         "study_positive_coverage": (overall["tp"] + overall["fn"]) / study_positive if study_positive else None,
                         "per_tile": rows}
    write_json(out / "summary.json", {"datasets": "GBMT-SLID event inventories; Earth Search Sentinel-2; Copernicus GLO-30 DSM",
               "event_results": scores, "sources": sources, "policy_sha256": sha256_file(POLICY),
               "scores": aggregate([r for v in scores.values() for r in v["per_tile"]]),
               "scope": "Public annotated event windows, all eligible non-overlapping 256 crops of each centered study area.",
               "limit": "New event diagnostic under selected acquisition dates/DSM. Population-wide performance and exact checkpoint training overlap have not been certified."})
    print(out / "summary.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--events", nargs="+", choices=EVENTS, default=list(EVENTS))
    parser.add_argument("--scenes", nargs=2, metavar=("PRE", "POST"), help="Reuse a selected STAC pair for one event")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.scenes and (not args.prepare or len(args.events) != 1):
        parser.error("--scenes requires --prepare and one event")
    if args.prepare:
        for event in args.events:
            prepare(event, args.scenes or (None, None))
    else:
        evaluate(args.events, args.device)
