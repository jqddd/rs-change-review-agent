"""Score the pinned Prithvi task checkpoint on the author's HLS BurnScars test split."""
import argparse
from pathlib import Path
import re
import sys
import tarfile
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from evaluation.core import aggregate, counts, digest_json, read_json, sha256_file, write_json

DATA = ROOT / "RS-Dataset" / "HLS-BurnScars"
ARCHIVE = DATA / "hls_burn_scars.tar.gz"
ARCHIVE_SHA = "4e6f99a75cb2c500547b20662a15cbd531dc421376f815e91846ea542798e8e6"
SPLITS = {
    "train": "f1dca5c488c7a7451f3aa82f20677c18b3b22a2d96b59d68215494e3dba6f393",
    "val": "50a98be7974a2fec73af62b5f54063d938bcfe93cd9802b90eb33eb78f4d7f3e",
    "test": "c61ddcb5a434da3f5e63edd7c87549af104c6cc69345876a8ed770844bab1788",
}
MEMBER = re.compile(r"(T\d{2}[A-Z]{3}\.\d{7}\.v1)\.4(_merged|\.mask)\.tif$")


def prepare(count, index_path):
    splits = {}
    for name, checksum in SPLITS.items():
        path = DATA / f"model-{name}.txt"
        if sha256_file(path) != checksum:
            raise ValueError(f"Unexpected author {name} list checksum")
        lines = path.read_text(encoding="utf-8").splitlines()
        if len(lines) != len(set(lines)):
            raise ValueError(f"Duplicate IDs in {name} split")
        splits[name] = set(lines)
    train, val, test = (splits[key] for key in SPLITS)
    if train & test or val & test or train & val or not 0 < count <= len(test):
        raise ValueError("Split IDs overlap or requested sample count is invalid")
    if sha256_file(ARCHIVE) != ARCHIVE_SHA:
        raise ValueError("Unexpected author HLS archive SHA256")
    selected = sorted(test, key=lambda name: digest_json(["hls-prithvi-test-v1", name]))[:count]
    rows = {name: {} for name in selected}
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(ARCHIVE, "r|gz") as archive:
        for member in archive:
            match = MEMBER.search(member.name)
            if not match or match[1] not in rows:
                continue
            key, role = match[1], {"_merged": "image", ".mask": "label"}[match[2]]
            if not member.isfile() or member.size > 16_000_000 or role in rows[key]:
                raise ValueError(f"Unexpected archive member {member.name}")
            path = index_path.parent / f"{key}-{role}.tif"
            with archive.extractfile(member) as stream:
                path.write_bytes(stream.read())
            rows[key][role] = {"path": str(path), "sha256": sha256_file(path), "member": member.name}
    if any(set(row) != {"image", "label"} for row in rows.values()):
        raise ValueError("Incomplete author test set extraction")
    test_tiles = {name.split(".")[0] for name in selected}
    train_tiles = {name.split(".")[0] for name in train}
    write_json(index_path, {"archive_sha256": ARCHIVE_SHA, "model_split_sha256": SPLITS,
                           "split_revision": "a3f2c410e45b8ac7417976614528a872f024d831",
                           "available_test_pairs": len(test), "rows": rows,
                           "evaluated_tile_ids_in_training": sorted(test_tiles & train_tiles)})
    print(f"Prepared {count} samples: {index_path}", flush=True)


def evaluate(index_path, sample_count):
    import torch
    from algorithms.multidomain_common import raster, write_raster
    from algorithms.prithvi_burn.inference import MEAN, STD, load_model

    index = read_json(index_path)
    if (index["archive_sha256"] != ARCHIVE_SHA or index["model_split_sha256"] != SPLITS
            or len(index["rows"]) != sample_count):
        raise ValueError("Unexpected HLS manifest")
    torch.set_num_threads(4)
    model, checkpoint, tensors = load_model()
    out = ROOT / "reports" / "labelled-task-coverage" / f"hls-prithvi-{uuid4().hex[:8]}"
    out.mkdir(parents=True)
    rows = []
    for name, item in index["rows"].items():
        files = {}
        for role, source in item.items():
            path = Path(source["path"])
            if sha256_file(path) != source["sha256"]:
                raise ValueError(f"Test raster changed: {path}")
            files[role] = path
        image, valid, grid = raster(files["image"])
        label, label_valid, _ = raster(files["label"], reference=grid)
        if image.shape != (6, 512, 512) or label.shape != (1, 512, 512):
            raise ValueError("Expected native six-band image and one-band label")
        if not np.isin(label[0, label_valid], (-1, 0, 1, 255)).all():
            raise ValueError(f"Unexpected burn label encoding in {name}")
        if not valid.any() or np.any((image[:, valid] < -.1) | (image[:, valid] > 1.5)):
            raise ValueError(f"Expected physical reflectance in {name}")
        x = ((np.where(valid[None], image, 0) - MEAN) / STD).astype(np.float32)
        started = perf_counter()
        with torch.inference_mode():
            logits = model(torch.from_numpy(x)[None]).output
        if logits.shape != (1, 2, 512, 512) or not torch.isfinite(logits).all():
            raise RuntimeError("Invalid Prithvi BurnScars logits")
        mask = logits.argmax(1)[0].numpy().astype(np.uint8)
        elapsed = perf_counter() - started
        score_valid = valid & label_valid & np.isin(label[0], (0, 1))
        if not score_valid.any():
            raise ValueError(f"No valid scored pixels in {name}")
        mask[~valid] = 255
        artifact = write_raster(out, name, mask, grid, 255)
        rows.append({"name": name, **counts(mask[score_valid] == 1, label[0, score_valid] == 1),
                     "model_input_valid_pixels": int(valid.sum()), "seconds": elapsed, "prediction": artifact})
        print(f"{len(rows)}/{sample_count}: {name}", flush=True)
    write_json(out / "per_sample.json", rows)
    write_json(out / "summary.json", {"dataset": "HLS BurnScars", "model": "Prithvi EO2 300M + UNet",
               "source": "https://huggingface.co/datasets/ibm-nasa-geospatial/hls_burn_scars",
               "device": "cpu", "checkpoint": checkpoint, "loaded_tensors": tensors,
               "manifest": str(index_path), "manifest_sha256": sha256_file(index_path),
               "available_test_pairs": index["available_test_pairs"],
               "evaluated_tile_ids_in_training": index["evaluated_tile_ids_in_training"],
               "scope": "Author checkpoint test split, fixed hash sample, native 512, single-date burn scar segmentation",
               "preprocessing": "Source nodata and finite mask only for inference, label ignore used only in scoring",
               "scores": aggregate(rows)})
    print(out / "summary.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--count", type=int, default=24)
    args = parser.parse_args()
    manifest = DATA / f"annotated-test-{args.count}" / "manifest.json"
    if args.prepare:
        prepare(args.count, manifest)
    else:
        evaluate(manifest, args.count)
