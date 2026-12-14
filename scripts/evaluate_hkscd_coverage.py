"""Score native CloudCompare M3C2 on real, labeled HKSCD test point clouds."""
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from algorithms.m3c2.inference import MAX_POINTS, execute_native, parse_native
from evaluation.core import aggregate, counts, digest_json, sha256_file, write_json

DATA = ROOT / "RS-Dataset" / "UrbanSCD"
TEST = DATA / "Test" / "11-NE-12B"
SIZE = 48
HALO = 2
POLICY = {"normal_mode": "vertical_positive_z", "normal_diameter_m": 2.0,
          "projection_diameter_m": 2.0, "search_half_length_m": 5.0, "min_points": 5, "max_threads": 2}


def read_cloud(path):
    with path.open("rb") as source:
        header = [source.readline().decode("ascii").strip() for _ in range(12)]
        offset = source.tell()
    schema = ["property float32 x", "property float32 y", "property float32 z", "property uint8 red",
              "property uint8 green", "property uint8 blue", "property float32 class", "property float32 cd_type"]
    if (header[:2] != ["ply", "format binary_little_endian 1.0"] or not header[2].startswith("element vertex ")
            or header[3:11] != schema or header[11] != "end_header"):
        raise ValueError(f"Unexpected HKSCD PLY schema: {path}")
    dtype = np.dtype([(p.split()[2], "<f4" if "float32" in p else "u1") for p in schema])
    size = int(header[2].split()[-1])
    if path.stat().st_size != offset + size * dtype.itemsize:
        raise ValueError(f"Invalid HKSCD PLY length: {path}")
    cloud = np.memmap(path, mode="r", offset=offset, dtype=dtype, shape=(size,))
    if not np.isin(cloud["cd_type"], (0, 1)).all():
        raise ValueError(f"Unexpected binary change target: {path}")
    return cloud


def select_rect(cloud, left, bottom, halo=0):
    return ((cloud["x"] >= left - halo) & (cloud["x"] < left + SIZE + halo)
            & (cloud["y"] >= bottom - halo) & (cloud["y"] < bottom + SIZE + halo))


def prepare_cloud(cloud, spatial, left, bottom):
    points = np.column_stack([cloud[key][spatial] for key in "xyz"]).astype(np.float64)
    labels = cloud["cd_type"][spatial]
    # Match the tool's unique-point contract and bound each native process.
    xyz, keep = np.unique(points, axis=0, return_index=True)
    if len(xyz) > MAX_POINTS:
        spacing = 0.12
        _, selected = np.unique(np.floor(xyz / spacing).astype(np.int64), axis=0, return_index=True)
        xyz, keep = xyz[selected], keep[selected]
    if len(xyz) > MAX_POINTS:
        raise ValueError("Tile exceeds native CloudCompare point budget after fixed thinning")
    scored = ((xyz[:, 0] >= left) & (xyz[:, 0] < left + SIZE)
              & (xyz[:, 1] >= bottom) & (xyz[:, 1] < bottom + SIZE))
    return xyz, labels[keep] == 1, scored


def main():
    paths = [TEST / f"pointCloud{phase}.ply" for phase in (0, 1)]
    a, b = (read_cloud(path) for path in paths)
    locations = [(x, y) for x in range(-384, 384, SIZE) for y in range(-336, 336, SIZE)]
    locations.sort(key=lambda cell: digest_json(["hkscd-11-NE-12B-fixed-test-v1", *cell]))
    output = ROOT / "reports" / "labelled-task-coverage" / f"hkscd-m3c2-{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    rows = []
    runtime = None
    for x, y in locations:
        if any(np.count_nonzero(select_rect(cloud, x, y)) < 1000 for cloud in (a, b)):
            continue
        a_xyz, truth, inner = prepare_cloud(a, select_rect(a, x, y, HALO), x, y)
        b_xyz, _, _ = prepare_cloud(b, select_rect(b, x, y, HALO), x, y)
        origin = np.floor(a_xyz.mean(axis=0))
        data = {"before": a_xyz, "local": {"before": a_xyz - origin, "after": b_xyz - origin},
                "registration_error": 0.05, "policy": POLICY}
        target = output / f"tile-{x}-{y}"
        target.mkdir()
        path, _, log, runtime, _ = execute_native(data, target)
        native, valid, predicted, _ = parse_native(path, data)
        scored = inner & valid
        np.savez_compressed(target / "point_scores.npz", xyz=a_xyz[inner], predicted=predicted[inner],
                            truth=truth[inner], distance=native["m3c2distance"][inner], valid=valid[inner])
        rows.append({"tile": [x, y], "reference_points": int(inner.sum()), "scored_points": int(scored.sum()),
                     "unknown_positive_points": int((inner & ~valid & truth).sum()), "log": str(log),
                     "score": counts(predicted[scored] == 1, truth[scored])})
        print(f"{len(rows)}/12: {x}, {y}, scored={scored.sum()}", flush=True)
        if len(rows) == 12:
            break
    if len(rows) != 12:
        raise ValueError("Missing comparable point tiles in the published test pair")
    scored = sum(row["scored_points"] for row in rows)
    total = sum(row["reference_points"] for row in rows)
    write_json(output / "per_sample.json", rows)
    write_json(output / "summary.json", {"dataset": "HKSCD Test/11-NE-12B", "source": "https://doi.org/10.6084/m9.figshare.31745005",
               "input_sha256": {path.name: sha256_file(path) for path in paths},
               "archive_range_sha256": sha256_file(DATA / "hkscd-test-160MiB-prefix.rar"),
               "scope": "12 fixed ID-hash 48 m tiles with both source clouds, 2 m input halo, no GT-driven tile selection.",
               "policy": POLICY, "engineering_registration_tolerance_m": 0.05,
               "native_runtime": runtime, "scores": aggregate([row["score"] for row in rows]),
               "valid_coverage": scored / total, "reference_points": total, "scored_points": scored,
               "limit": "Point-level change annotations are real. M3C2 significance against cd_type measures binary agreement on supported points; the data provide no independent surveyed signed-distance truth."})
    print(output / "summary.json", flush=True)


if __name__ == "__main__":
    main()
