"""Snapshot only files explicitly authorized by the host. Uploaded JSON cannot grant file access."""
import csv
from datetime import date
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from shutil import copyfile
import stat
from zipfile import ZipFile

import numpy as np
import rasterio
from rasterio.enums import MaskFlags

from agent_framework.scene_spatial import InputNeeded, digest
from agent_framework.tool_selection import ASSET_FIELDS
from .bindings import _pin, _write


def local_file(value):
    if not isinstance(value, (str, Path)):
        raise InputNeeded("authorized_file_required", "files")
    path = Path(value)
    if (not path.is_absolute() or path.anchor.startswith(("//", "\\\\"))
            or path.is_symlink() or not path.is_file() or not stat.S_ISREG(path.stat().st_mode)):
        raise InputNeeded("authorized_local_file_required", "files")
    return path.resolve(strict=True)


def snapshot(source, dest, expected=None):
    source = local_file(source)
    pin = expected or digest(source)
    if dest.exists() or dest.is_symlink():
        raise ValueError("Duplicate snapshot name")
    copyfile(source, dest)
    if digest(dest) != pin or digest(source) != pin:
        raise InputNeeded("input_digest_mismatch", "files")
    return dest


def metadata_only(value):
    """Metadata is descriptive. Paths, deployment policies and services are always provided separately."""
    if isinstance(value, list):
        for item in value:
            metadata_only(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key in ASSET_FIELDS or key in {"services", "policy", "command", "env", "policy_sha256"}:
                raise InputNeeded("metadata_cannot_bind_files_or_services", "facts")
            metadata_only(item)


def parse_day(value, field):
    try:
        day = date.fromisoformat(value)
        if value != day.isoformat():
            raise ValueError
        return day
    except (TypeError, ValueError) as exc:
        raise InputNeeded("iso_date_required", field) from exc


def _tiff(path):
    if path.suffix.lower() not in (".tif", ".tiff"):
        raise InputNeeded("geotiff_required", "files")
    with path.open("rb") as stream:
        if stream.read(4) not in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
            raise InputNeeded("geotiff_required", "files")
    return rasterio.open(path, driver="GTiff")


def _acquisition(tags):
    dates = set()
    for k, value in tags.items():
        if k.upper() in {"DATE_ACQUIRED", "ACQUISITION_DATE", "SENSING_TIME", "DATE_OBS"}:
            dates.add(parse_day(value[:10], "date").isoformat())
    if len(dates) > 1:
        raise InputNeeded("conflicting_acquisition_dates", "date")
    return next(iter(dates), None)


class Assets:
    def __init__(self, work, files):
        self.root = work / "inputs"
        self.root.mkdir(mode=0o700)
        if not isinstance(files, dict) or any(not isinstance(k, str) or not re.fullmatch(
                r"[a-z][A-Za-z0-9_]{0,63}", k) for k in files):
            raise InputNeeded("invalid_file_role", "files")
        self.files = files
        self.used = {}
        self.observations = {}
        self.headers = {}
        self.grid = None

    def require(self, *roles):
        missing = [k for k in roles if k not in self.files]
        if missing:
            raise InputNeeded("missing_uploaded_files", *missing)

    def take(self, role, suffixes):
        self.require(role)
        path = local_file(self.files[role])
        if role in {"before", "after", "pre_event_1", "pre_event_2", "post_event"} or re.fullmatch(r"obs_\d+", role):
            stamp = path.stat()
            previous = self.observations.setdefault((stamp.st_dev, stamp.st_ino), role)
            if previous != role:
                raise InputNeeded("distinct_observations_required", role, previous)
        ext = path.suffix.lower()
        if ext not in suffixes:
            raise InputNeeded("unexpected_file_type", role)
        if role not in self.used:
            if ext in (".tif", ".tiff") and (any(Path(str(path) + s).exists()
                    for s in (".msk", ".aux.xml", ".ovr", "w")) or any(
                    path.with_suffix(s).exists() for s in (".wld", ".tab", ".tfw"))):
                raise InputNeeded("unregistered_raster_sidecar", role)
            self.used[role] = snapshot(path, self.root / (role + ext))
        return self.used[role]

    def raster(self, role, *, count=None, size=None):
        if role not in self.headers:
            path = self.take(role, {".tif", ".tiff"})
            with _tiff(path) as ds:
                if (ds.crs is None or not np.isfinite(ds.transform).all()
                        or ds.transform.is_degenerate or ds.transform.is_identity or ds.gcps[0]
                        or ds.rpcs or ds.subdatasets or len(ds.files) != 1):
                    raise InputNeeded("embedded_geographic_grid_required", role)
                grid = (ds.width, ds.height, ds.crs, ds.transform)
                if self.grid is None:
                    self.grid = grid
                elif self.grid != grid:
                    raise InputNeeded("grid_metadata_disagree", role)
                self.headers[role] = dict(path=path, count=ds.count, dtypes=ds.dtypes,
                    bands=list(ds.descriptions), colors=[c.name for c in ds.colorinterp],
                    scale=list(ds.scales), offset=list(ds.offsets), date=_acquisition(ds.tags()))
        header = self.headers[role]
        if count is not None and header["count"] != count:
            raise InputNeeded("wrong_band_count", role)
        if size and self.grid[:2] != (size, size):
            raise InputNeeded("native_dimensions_required", role)
        return header

    def mask(self, role, image, facts, *, full=False):
        """Never infer cloud-free coverage from missing NoData metadata."""
        mask_role = role + "_valid" if role else "valid_mask"
        if facts.get("fully_valid") is True and facts.get("use_dataset_mask") is True:
            raise InputNeeded("conflicting_validity_sources", mask_role)
        if mask_role in self.files:
            p = self.raster(mask_role, count=1)["path"]
            with _tiff(p) as ds:
                if ds.dtypes[0] != "uint8":
                    raise InputNeeded("uint8_validity_required", mask_role)
                for _, window in ds.block_windows(1):
                    data = ds.read(1, window=window)
                    if (not np.isin(data, [0, 1]).all() or ((full or facts.get("fully_valid") is True) and not data.all())
                            or np.any((data == 1) & (ds.read_masks(1, window=window) != 255))):
                        raise InputNeeded("invalid_support_mask", mask_role)
            return str(p)
        if facts.get("fully_valid") is not True and facts.get("use_dataset_mask") is not True:
            raise InputNeeded("valid_support_required", mask_role, (role + ".fully_valid").strip("."))
        if image is None:
            raise InputNeeded("joint_valid_mask_required", mask_role)
        p = self.root / (mask_role + ".tif")
        with _tiff(image) as src:
            if facts.get("fully_valid") is not True and any(MaskFlags.all_valid in f for f in src.mask_flag_enums):
                raise InputNeeded("explicit_support_missing", mask_role)
            with rasterio.open(p, "w", driver="GTiff", width=src.width, height=src.height, crs=src.crs,
                               transform=src.transform, dtype="uint8", count=1) as dst:
                for _, window in src.block_windows(1):
                    valid = (src.read_masks(window=window) == 255).all(axis=0)
                    if not valid.all() and (full or facts.get("fully_valid") is True):
                        raise InputNeeded("invalid_support_mask", mask_role)
                    dst.write(valid.astype("uint8"), 1, window=window)
        return str(p)

    def finish(self):
        extra = sorted(self.files.keys() - self.used.keys())
        if extra:
            raise InputNeeded("unexpected_file_roles", *extra)


def load_json(path):
    if path.stat().st_size > 2_000_000:
        raise InputNeeded("oversized_metadata", "metadata")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def series(assets, role):
    """Accept the existing integer NPZ contract or a lossless, named-column CSV."""
    path = assets.take(role, {".npz", ".csv"})
    if path.stat().st_size > 16 * 1024**2:
        raise InputNeeded("oversized_time_series", role)
    if path.suffix == ".npz":
        with ZipFile(path) as archive:
            if (len(archive.infolist()) != 3 or sum(i.file_size for i in archive.infolist()) > 32 * 1024**2
                    or set(archive.namelist()) != {"dates.npy", "values.npy", "qa.npy"}):
                raise InputNeeded("invalid_npz_series", role)
        with np.load(path, allow_pickle=False) as arrays:
            dates, values, qa = [arrays[k] for k in ("dates", "values", "qa")]
            if (dates.ndim != 1 or not len(dates) or qa.shape != dates.shape or values.shape != (len(dates), 6)
                    or any(v.dtype.kind not in "iu" for v in (dates, values, qa))):
                raise InputNeeded("invalid_npz_series", role)
        return str(path)
    columns = ["date", "blue", "green", "red", "nir", "swir1", "swir2", "qa"]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, []) != columns:
            raise InputNeeded("invalid_series_columns", role)
        rows = []
        for row in reader:
            if len(row) != len(columns) or len(rows) >= 28000:
                raise InputNeeded("invalid_time_series", role)
            rows.append([parse_day(row[0], role + ".date").toordinal(), *map(int, row[1:])])
    if not rows:
        raise InputNeeded("empty_series", role)
    data = np.asarray(rows, dtype="int64")
    output = path.with_suffix(".npz")
    np.savez_compressed(output, dates=data[:, 0], values=data[:, 1:7], qa=data[:, 7])
    return str(output)


def rebind_approved(work, inputs, assets):
    """Repack an existing host-approved manifest set. Never follow a path learned only from JSON."""
    folder = work / "inputs"
    folder.mkdir(mode=0o700)
    if set(inputs) - {"manifest", "update", "state"} or not inputs:
        raise InputNeeded("invalid_manifest_roles", "inputs")
    approved = {}
    for pin in assets:
        p = local_file(pin["path"])
        if (p in approved or not re.fullmatch("[0-9a-f]{64}", pin["sha256"]) or
                p.suffix.lower() not in {".tif", ".tiff", ".json", ".npz", ".csv", ".png", ".jpg", ".jpeg"}):
            raise InputNeeded("invalid_asset_list", "assets")
        approved[p] = pin["sha256"]
    used, result = {}, {}

    def rewrite(value, parent):
        if isinstance(value, list):
            return [rewrite(item, parent) for item in value]
        if not isinstance(value, dict):
            return value
        obj = {}
        for key, item in value.items():
            if key in ("source", "source_preparation", "identity"):
                obj[key] = item
            elif key in ASSET_FIELDS and isinstance(item, str):
                src = Path(os.path.normpath(parent / item))
                if src not in approved:
                    raise InputNeeded("unapproved_manifest_reference", "assets")
                if src not in used:
                    name = f"asset-{len(used):04d}" + src.suffix.lower()
                    used[src] = snapshot(src, folder / name, approved[src])
                obj[key] = str(used[src])
            else:
                obj[key] = rewrite(item, parent)
        return obj

    for role, pin in inputs.items():
        p = local_file(pin["path"])
        if p.stat().st_size > 2_000_000:
            raise InputNeeded("oversized_metadata", role)
        data = p.read_bytes()
        if sha256(data).hexdigest() != pin["sha256"]:
            raise InputNeeded("input_digest_mismatch", role)
        value = rewrite(json.loads(data.decode("utf-8-sig")), p.parent)
        result[role] = _write(folder / (role + ".json"), value)
    if used.keys() != approved.keys():
        raise InputNeeded("unused_manifest_asset", "assets")
    return result
