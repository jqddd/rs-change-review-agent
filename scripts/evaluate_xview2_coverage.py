"""Evaluate ChangeOS localization and damage classes on a verified xView2 test shard."""
import argparse
from collections import defaultdict
from io import BytesIO
from pathlib import Path, PurePosixPath
import sys
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image

from evaluation.core import aggregate, counts, digest_json, metrics, read_json, semantic_metrics, sha256_file, write_json

DATA = ROOT / "RS-Dataset" / "xView2"
ARCHIVE = DATA / "test-00000-of-00006.parquet"
CHECKSUM = "c3a09be474867b42751860a19539dc0c2572a4aa9e97f3c414a704054307d78c"
KEYS = ("t1_image", "t2_image", "t1_mask", "t2_mask")
LABELS = ["background", "no_damage", "minor_damage", "major_damage", "destroyed"]


def prepare(count):
    import pyarrow.parquet as pq

    if sha256_file(ARCHIVE) != CHECKSUM:
        raise ValueError("Unexpected publisher test shard checksum")
    parquet = pq.ParquetFile(ARCHIVE)
    names = parquet.read(columns=["image_name"])["image_name"].to_pylist()
    if not 0 < count <= len(names) or len(set(names)) != len(names):
        raise ValueError("Expected unique source IDs and a count within the shard")
    selection = set(sorted(names, key=lambda name: digest_json(["xview2-test-v1", name]))[:count])
    directory = DATA / f"annotated-test-{count}"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for batch in parquet.iter_batches(batch_size=8):
        for row in batch.to_pylist():
            name = row["image_name"]
            if name not in selection:
                continue
            if not name.startswith("test/images/"):
                raise ValueError(f"Unexpected test split path {name}")
            name = PurePosixPath(name).name
            if not name.replace("-", "").replace("_", "").isalnum():
                raise ValueError("Unsafe source raster ID")
            files = {}
            for role in KEYS:
                path = directory / f"{name}-{role}.png"
                with Image.open(BytesIO(row[role]["bytes"])) as image:
                    if image.size != (1024, 1024) or image.mode != ("RGB" if role.endswith("image") else "L"):
                        raise ValueError("Expected native xView2 RGB images and byte label masks")
                    image.save(path)
                files[role] = {"path": str(path), "sha256": sha256_file(path)}
            rows.append({"name": name, "event": name.rsplit("_", 1)[0], "files": files})
    if len(rows) != count:
        raise ValueError("Incomplete source sample set")
    output = directory / "manifest.json"
    write_json(output, {"source": "https://huggingface.co/datasets/EVER-Z/torchange_xView2",
                        "revision": "cda47e44377258222166dac63a85068e8bdca446",
                        "source_sha256": CHECKSUM, "scope": "first published test shard, sampled by fixed ID hash",
                        "rows": rows, "available_pairs_in_shard": len(names)})
    print(output, flush=True)


def evaluate(count, device):
    from algorithms.changeos.backend import ChangeOSBackend, checkpoint_profile, object_vote

    index_path = DATA / f"annotated-test-{count}" / "manifest.json"
    index = read_json(index_path)
    if index.get("source_sha256") != CHECKSUM or len(index["rows"]) != count:
        raise ValueError("Unexpected test manifest")
    backend = ChangeOSBackend(checkpoint_profile(require_available=True), device)
    out = ROOT / "reports" / "labelled-task-coverage" / f"xview2-changeos-{uuid4().hex[:8]}"
    masks = out / "predictions"
    masks.mkdir(parents=True)
    per_pair, per_event = [], defaultdict(list)
    total_matrix = np.zeros((5, 5), dtype=np.int64)
    for row in index["rows"]:
        values = {}
        for key, artifact in row["files"].items():
            path = Path(artifact["path"])
            if sha256_file(path) != artifact["sha256"]:
                raise ValueError(f"Test raster changed: {path}")
            with Image.open(path) as image:
                values[key] = np.asarray(image)
        loc_truth, damage_truth = (values[key] for key in ("t1_mask", "t2_mask"))
        if not np.isin(loc_truth, (0, 1, 255)).all() or not np.isin(damage_truth, (*range(5), 255)).all():
            raise ValueError("Unexpected xView2 reference class encoding")
        started = perf_counter()
        a, b = (np.moveaxis(values[key], 2, 0) for key in ("t1_image", "t2_image"))
        result = backend.predict(a, b)
        damage = object_vote(result["building"], result["pixel_damage"])
        elapsed = perf_counter() - started
        loc_valid, damage_valid = loc_truth != 255, damage_truth != 255
        localization = metrics(counts(result["building"][loc_valid], loc_truth[loc_valid] == 1))
        matrix = np.bincount(5 * damage_truth[damage_valid] + damage[damage_valid], minlength=25).reshape(5, 5)
        total_matrix += matrix
        for suffix, array in (("location", result["building"]), ("damage", damage)):
            Image.fromarray(array.astype(np.uint8)).save(masks / f"{row['name']}-{suffix}.png")
        per_pair.append({"name": row["name"], "event": row["event"], "localization": localization,
                         "damage_confusion_gt_rows": matrix.tolist(), "seconds": elapsed})
        per_event[row["event"]].append(localization)
    write_json(out / "summary.json", {"dataset": "xview2", "model": "changeos-r18", "samples": len(per_pair),
               "manifest": str(index_path), "manifest_sha256": sha256_file(index_path), "scope": index["scope"],
               "provenance": backend.provenance(), "damage_labels": LABELS,
               "localization_scores": aggregate([row["localization"] for row in per_pair]),
               "damage_scores": semantic_metrics(total_matrix, list(range(5))),
               "events": {key: aggregate(rows) for key, rows in sorted(per_event.items())},
               "limit": "Pixel-level sample diagnostic, separate from official challenge score and exact training-overlap audit"})
    write_json(out / "per_sample.json", per_pair)
    print(out / "summary.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.prepare:
        prepare(args.count)
    else:
        evaluate(args.count, args.device)
