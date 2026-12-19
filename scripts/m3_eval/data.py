"""Frozen case storage and image readers. Measurements never receive paths or case metadata."""
from __future__ import annotations
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "work/m3-benchmark"
FROZEN = RUN / "inputs"
MAIN = ROOT / "work/m3-step12/benchmark"
OLD = ROOT / "work/m3-v2"
OLDER = ROOT / "work/m3-next"


def digest(raw):
    return sha256(raw).hexdigest()


def checked(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"Digest mismatch in {path}")
    return raw


def file_sha(path):
    h = sha256()
    with path.open("rb") as f:
        for raw in iter(lambda: f.read(1048576), b""):
            h.update(raw)
    return h.hexdigest()


def read_lines(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def dump(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, allow_nan=False, ensure_ascii=False, indent=2)


def emit(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n")


def csv_write(path, data):
    if not data:
        raise ValueError("empty csv")
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in data for k in r)))
        writer.writeheader()
        writer.writerows(data)


def cases(root=FROZEN):
    meta = json.loads((root / "freeze.json").read_bytes())
    raw = checked(root / "manifest.jsonl", meta["manifest_sha256"])
    rows = list(map(json.loads, raw.splitlines()))
    if len(rows) != meta["count"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Incomplete case set")
    return rows


def read_pair(row, root=FROZEN, *, border=False):
    raw = checked(root / "rgb" / f"{row['i']:05d}.npz", row["sha256"])
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        a, b = data["a"], data["b"]
    x, y = row["origin"]
    if a.shape != (256,256,3) or b.ndim != 3 or b.shape[2] != 3 or min(x,y) < 0 or (
            a.dtype != np.uint8 or b.dtype != np.uint8 or x+256>b.shape[1] or y+256>b.shape[0]):
        raise ValueError("Corrupt target")
    return (a, b, x, y) if border else (a, b[y:y+256,x:x+256].copy())
