"""Prepare and score native SECOND test pairs from the ChangeMamba release."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
import sys
from time import perf_counter
from uuid import uuid4
from zipfile import ZipFile
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image

from evaluation.core import aggregate, counts, read_json, semantic_metrics, sha256_file, write_json
from scripts.prepare_labelled_change_pairs import selected_ids
from scripts.prepare_valais_review import extract_member, remote_bytes

URL = "https://zenodo.org/records/15479555/files/SECOND.zip?download=1"
RANGE_URL = "https://zenodo.org/api/records/15479555/files/SECOND.zip/content"
SIZE = 3_837_645_776
MD5 = "0f1dae03304bd7a05a9bea9a792a0c89"
TAIL_SIZE = 2**22
DATA = ROOT / "RS-Dataset" / "SECOND"
ROLES = {"before": "T1", "after": "T2", "binary": "GT_CD", "semantic_before": "GT_T1", "semantic_after": "GT_T2"}


def prepare(index_path, count, proxy, workers):
    index_path.parent.mkdir(parents=True, exist_ok=True)
    full = DATA / "SECOND.zip"
    base = 0
    tail = DATA / "SECOND-directory.bin"
    if full.is_file():
        with full.open("rb") as stream:
            if full.stat().st_size != SIZE or hashlib.file_digest(stream, "md5").hexdigest() != MD5:
                raise ValueError("SECOND.zip does not match the publisher checksum")
    else:
        if not tail.is_file():
            tail.write_bytes(remote_bytes(RANGE_URL, SIZE-TAIL_SIZE, SIZE-1, SIZE, proxy))
        if tail.stat().st_size != TAIL_SIZE:
            raise ValueError("Unexpected SECOND directory size")
        base = SIZE - TAIL_SIZE
    with ZipFile(full if full.is_file() else tail) as archive:
        members = {info.filename: info for info in archive.infolist()}

    def get(member):
        info = members[member]
        if full.is_file():
            with ZipFile(full) as archive:
                data = archive.read(info)
        else:
            data = extract_member(info, info.header_offset + base, SIZE, RANGE_URL, proxy, max_member_bytes=16_000_000)
        return data

    split = {}
    for name in ("train", "test"):
        data = get(f"SECOND/{name}.txt")
        ids = data.decode("utf-8-sig").split()
        if len(set(ids)) != len(ids) or any(not re.fullmatch(r"\d{5}(?:\.png)?", value) for value in ids):
            raise ValueError(f"Expected unique SECOND sample names in {name}")
        split[name] = {Path(value).stem for value in ids}
    if split["train"] & split["test"]:
        raise ValueError("Train/test overlap in publisher lists")

    def fetch(name):
        row = {}
        for role, folder in ROLES.items():
            member = f"SECOND/test/{folder}/{name}.png"
            info = members[member]
            path = index_path.parent / f"{name}-{role}.png"
            data = path.read_bytes() if path.is_file() and path.stat().st_size == info.file_size else b""
            if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
                data = get(member)
                path.write_bytes(data)
            crc = f"{info.CRC:08x}"
            row[role] = {"path": str(path), "sha256": sha256_file(path), "crc32": crc, "member": member}
        return row

    selection = selected_ids(split["test"], count, "second")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = dict(zip(selection, pool.map(fetch, selection)))
    write_json(index_path, {"source": URL, "archive_bytes": SIZE, "available_test_pairs": len(split["test"]),
                           "archive_verification": ("publisher full ZIP MD5 and per-member ZIP CRC32" if full.is_file()
                                                    else "exact HTTP Range and per-member ZIP CRC32"),
                           "train_test_id_overlap": 0, "rows": rows})
    print(index_path, flush=True)


def evaluate(index_path, count, device):
    from mcp_services.mambascd_second.backend import LABELS, SemanticChangeDetector

    index = read_json(index_path)
    if index["source"] != URL or len(index["rows"]) != count:
        raise ValueError("Unexpected SECOND test manifest")
    weight = ROOT / "RS-Weight" / "mambascd_second" / "MambaSCD_Tiny_SECOND_SeK_0.2208.pth"
    backend = SemanticChangeDetector(weight, device)
    out = ROOT / "reports" / "labelled-task-coverage" / f"second-mambascd-{uuid4().hex[:8]}"
    masks = out / "predictions"
    masks.mkdir(parents=True)
    rows = []
    dates = ("semantic_before", "semantic_after")
    totals = {key: np.zeros((7, 7), dtype=np.int64) for key in dates}
    for name, artifacts in index["rows"].items():
        paths, labels = {}, {}
        for role, source in artifacts.items():
            path = Path(source["path"])
            if sha256_file(path) != source["sha256"]:
                raise ValueError(f"SECOND sample hash differs: {path}")
            paths[role] = path
            if role not in ("before", "after"):
                with Image.open(path) as image:
                    labels[role] = np.asarray(image)
        binary = labels["binary"]
        if binary.shape != (512, 512) or not np.isin(binary, (0, 1, 255)).all():
            raise ValueError("Unexpected SECOND binary label encoding")
        if any(a.shape != binary.shape or not np.isin(a, range(7)).all() for a in (labels[x] for x in dates)):
            raise ValueError("Unexpected SECOND semantic label encoding")
        started = perf_counter()
        result = backend.detect(paths["before"], paths["after"])
        elapsed = perf_counter() - started
        matrices = {}
        for key in dates:
            matrix = np.bincount((7 * labels[key].astype(np.int64) + result[key]).ravel(), minlength=49).reshape(7, 7)
            totals[key] += matrix
            matrices[key] = matrix.tolist()
        for key, array in result.items():
            Image.fromarray(array).save(masks / f"{name}-{key}.png")
        rows.append({"name": name, **counts(result["mask"] == 1, binary != 0),
                     "semantic_confusion_gt_rows": matrices, "seconds": elapsed})
        print(f"{len(rows)}/{count}: {name}", flush=True)
    write_json(out / "per_sample.json", rows)
    write_json(out / "summary.json", {"dataset": "SECOND", "manifest": str(index_path), "device": str(backend.device),
               "manifest_sha256": sha256_file(index_path), "available_test_pairs": index["available_test_pairs"],
               "provenance": backend.provenance(), "scope": "fixed ID-hash sample, native 512, no resize",
               "binary_scores": aggregate(rows), "class_names": LABELS,
               "semantic_scores": {key: semantic_metrics(matrix, list(range(7))) for key, matrix in totals.items()},
               "limit": "Pixel F1 and per-date mIoU diagnostic, not the author's SeK benchmark"})
    print(out / "summary.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--proxy")
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=2)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    index_path = DATA / f"annotated-test-{args.count}" / "manifest.json"
    if args.prepare:
        prepare(index_path, args.count, args.proxy, args.workers)
    else:
        evaluate(index_path, args.count, args.device)
