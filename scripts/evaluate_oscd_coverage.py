"""Evaluate FC-Siam-diff using official registered OSCD 13-band test city imagery."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import struct
import sys
from uuid import uuid4
from zipfile import ZipFile
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import rasterio
from PIL import Image

from algorithms.fc_siam_diff.backend import FCSiamDiffBackend, checkpoint_profile
from evaluation.core import aggregate, counts, metrics, read_json, sha256_file, write_json

DATA = ROOT / "RS-Dataset" / "OSCD"
URL = "https://partage.imt.fr/index.php/s/gKRaWgRnLMfwMGo/download"
SIZE = 512_716_711
TAIL_SIZE = 2**19
ENTRY = re.compile(r".+/([a-z_]+)/imgs_([12])_rect/(B[\dA]+)\.tif")


def extract_context(url, infos, target):
    from scripts.prepare_valais_review import remote_bytes

    first = min(info.header_offset for info in infos)
    end = max(info.header_offset + info.compress_size + 4095 for info in infos)
    blob = remote_bytes(url, first + SIZE - TAIL_SIZE, end + SIZE - TAIL_SIZE, SIZE, None)
    target.mkdir(parents=True, exist_ok=True)
    output = {}
    for info in infos:
        offset = info.header_offset - first
        header = struct.unpack_from("<4s5H3I2H", blob, offset)
        name_start = offset + 30
        payload_start = name_start + header[-2] + header[-1]
        name = blob[name_start:name_start + header[-2]].decode("utf-8")
        if header[0] != b"PK\x03\x04" or name != info.filename or info.compress_type != 8:
            raise ValueError("Unexpected OSCD member header")
        inflater = zlib.decompressobj(-15)
        raw = inflater.decompress(blob[payload_start:payload_start + info.compress_size], info.file_size + 1)
        if not inflater.eof or len(raw) != info.file_size or zlib.crc32(raw) != info.CRC:
            raise ValueError(f"CRC failed for {name}")
        match = ENTRY.fullmatch(name)
        path = target / f"{match[2]}-{match[3]}.tif"
        path.write_bytes(raw)
        output[f"{match[2]}-{match[3]}"] = {"path": str(path), "sha256": sha256_file(path)}
    return output


def prepare():
    from scripts.prepare_valais_review import remote_bytes

    directory = DATA / "images-directory.bin"
    if not directory.is_file():
        directory.write_bytes(remote_bytes(URL, SIZE-TAIL_SIZE, SIZE-1, SIZE, None))
    if directory.stat().st_size != TAIL_SIZE:
        raise ValueError("Unexpected ZIP central directory length")
    with ZipFile(DATA / "test-labels.zip") as labels:
        labels_by_city = {}
        for name in labels.namelist():
            if re.fullmatch(r".+/([a-z_]+)/cm/\1-cm\.tif", name):
                city = Path(name).parent.parent.name
                path = DATA / city / "label.tif"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(labels.read(name))
                labels_by_city[city] = {"path": str(path), "sha256": sha256_file(path)}
    if len(labels_by_city) != 10:
        raise ValueError("Expected all ten author test cities")
    groups = {(city, date): [] for city in labels_by_city for date in ("1", "2")}
    with ZipFile(directory) as images:
        for info in images.infolist():
            match = ENTRY.fullmatch(info.filename)
            if match and (match[1], match[2]) in groups:
                groups[(match[1], match[2])].append(info)
    bands = set(checkpoint_profile()["bands"])
    if any(len(group) != 13 or {ENTRY.fullmatch(i.filename)[3] for i in group} != bands for group in groups.values()):
        raise ValueError("Incomplete author-registered 13-band context")

    def fetch(key):
        city, _ = key
        paths = extract_context(URL, groups[key], DATA / city)
        print(f"Prepared {key}: {len(paths)} bands", flush=True)
        return city, paths

    manifest = {city: {"label": path} for city, path in labels_by_city.items()}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for city, paths in pool.map(fetch, groups):
            manifest[city].update(paths)
    write_json(DATA / "test-manifest.json", manifest)


def read_checked(artifact):
    path = Path(artifact["path"])
    if sha256_file(path) != artifact["sha256"]:
        raise ValueError(f"Source file differs: {path}")
    with rasterio.open(path) as source:
        return source.read(1, masked=True), source.crs, source.transform


def evaluate(device):
    manifest = DATA / "test-manifest.json"
    cities = read_json(manifest)
    profile = checkpoint_profile()
    model = FCSiamDiffBackend(profile, device)
    out = ROOT / "reports" / "labelled-task-coverage" / f"oscd-fc-siam-diff-{uuid4().hex[:8]}"
    out.mkdir(parents=True)
    rows = []
    for city, files in cities.items():
        dates = []
        grids = set()
        for date in (1, 2):
            arrays = []
            for band in profile["bands"]:
                image, crs, transform = read_checked(files[f"{date}-{band}"])
                grids.add((crs, transform, image.shape))
                arrays.append(image.astype(np.float64).filled(np.nan))
            scene = np.stack(arrays)
            valid = np.isfinite(scene).all(axis=0)
            mean, std = scene[:, valid].mean(), scene[:, valid].std()
            if not np.isfinite(std) or std <= 0:
                raise ValueError(f"Invalid city normalization: {city}")
            dates.append((np.where(valid, (scene - mean) / std, 0).astype(np.float32), valid))
        label, _, _ = read_checked(files["label"])
        labels = label.astype(np.uint8).filled(0)
        h, w = labels.shape
        if len(grids) != 1 or any(x[1].shape != (h, w) for x in dates):
            raise ValueError(f"Registered date/band grids and label dimensions differ: {city}")
        if min(h, w) < 96 or not np.isin(labels, (0, 1, 2)).all():
            raise ValueError(f"Invalid OSCD author label: {city}")
        prediction = np.full((h, w), 255, dtype=np.uint8)
        for y in range(0, h, 96):
            for x in range(0, w, 96):
                top, left = min(y, h - 96), min(x, w - 96)
                a, b = (a[:, top:top+96, left:left+96] for a, _ in dates)
                mask = model.predict(a, b)["labels"]
                prediction[y:top+96, x:left+96] = mask[y-top:, x-left:]
        valid = (labels != 0) & dates[0][1] & dates[1][1]
        if not valid.any() or np.any(prediction[valid] == 255):
            raise ValueError(f"Empty/partial city coverage: {city}")
        prediction[~valid] = 255
        path = out / f"{city}.png"
        Image.fromarray(prediction).save(path)
        rows.append({"city": city, "prediction_sha256": sha256_file(path),
                     **metrics(counts(prediction[valid] == 1, labels[valid] == 2))})
        print(city, int(valid.sum()), rows[-1]["f1"], flush=True)
    write_json(out / "per_sample.json", rows)
    write_json(out / "summary.json", {"dataset": "OSCD", "model": model.provenance(),
               "dataset_source": "https://rcdaudt.github.io/oscd/", "label_zip_sha256": sha256_file(DATA / "test-labels.zip"),
               "manifest": str(manifest), "manifest_sha256": sha256_file(manifest), "scores": aggregate(rows),
               "scope": "All ten official test cities, publisher rectified 13 bands, scalar z-score over each whole date scene. Native 96 windows, overlap scored once.",
               "limit": "Exact weight publisher training-city list is unavailable; do not assert independent training exclusion."})
    print(out / "summary.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        evaluate(args.device)
