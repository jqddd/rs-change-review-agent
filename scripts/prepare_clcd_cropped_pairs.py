"""Reassemble CLCD mirror quadrants into aligned RGB512 test triplets without resize."""
from collections import Counter
import itertools
from io import BytesIO
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from evaluation.core import sha256_file, write_json
from scripts.prepare_labelled_change_pairs import save_pair

DATA = ROOT / "RS-Dataset" / "CLCD"
REVISION = "be19071d5be3919f995dd903c7ff90ec6872c9d8"
SOURCES = {
    "train": ("train-00000-of-00001-f4e6400d631fa619.parquet", 360,
              "327fbcd19e0e54536316a9a815d336e103a8758ae62dd24b2544dce71cf5f114"),
    "val": ("val-00000-of-00001-3ad7e27abb77f8c4.parquet", 120,
            "402fcc1793f1d0f00ba047c109843c641aed7e99d4bf9d38a6f516a76e9a5f6f"),
    "test": ("test-00000-of-00001-16b08e795600127a.parquet", 120,
             "0f859bd7fea302ae03d28fd94894ee6c15ee0049131b207543dc6b9f8748cfda"),
}
LAYOUT = (0, 2, 1, 3)
PERMUTATIONS = tuple(itertools.permutations(range(4)))
ROLES = ("imageA", "imageB", "label")


def read_rows(path, expected):
    indexed = {}
    for row in pq.read_table(path, columns=list(ROLES)).to_pylist():
        names = [Path(row[key]["path"]).stem for key in ROLES]
        if len(set(names)) != 1 or not names[0].isdigit() or int(names[0]) in indexed:
            raise ValueError("Expected synchronized, unique numeric crop IDs")
        indexed[int(names[0])] = row
    if set(indexed) != set(range(4 * expected)):
        raise ValueError("Unexpected numeric crop range")
    return indexed


def assemble(parts):
    a, b, c, d = (parts[i] for i in LAYOUT)
    return np.concatenate((np.concatenate((a, b), axis=1), np.concatenate((c, d), axis=1)), axis=0)


def check_layout(a, b):
    array = np.concatenate((a, b), axis=-1).astype(np.int16)
    horizontal = np.abs(array[:, None, :, -1] - array[None, :, :, 0]).mean(axis=(2, 3))
    vertical = np.abs(array[:, None, -1, :] - array[None, :, 0, :]).mean(axis=(2, 3))
    scores = {(a, b, c, d): float((horizontal[a, b] + horizontal[c, d] + vertical[a, c] + vertical[b, d]) / 4)
              for a, b, c, d in PERMUTATIONS}
    best = min(scores.values())
    return scores[LAYOUT], scores[LAYOUT] <= best + 1e-12


def png(array):
    with BytesIO() as buffer:
        Image.fromarray(array).save(buffer, format="PNG")
        return buffer.getvalue()


def pair_fingerprint(before, after):
    return np.stack([np.array(Image.fromarray(rgb).resize((16, 16), Image.Resampling.BOX), dtype=np.int16)
                     for rgb in (before, after)])


def main():
    out = DATA / "reassembled-test-120"
    out.mkdir(parents=True, exist_ok=True)
    all_fingerprints, audit, test_rows = {}, {}, []
    for split, (filename, count, digest) in SOURCES.items():
        path = DATA / filename
        if sha256_file(path) != digest:
            raise ValueError(f"CLCD mirror shard checksum mismatch: {split}")
        raw = read_rows(path, count)
        fingerprints, seam_errors, consistent = [], [], 0
        for index in range(count):
            grouped = [raw[4 * index + offset] for offset in range(4)]
            images = {key: [] for key in ROLES}
            for row in grouped:
                for key in ROLES:
                    with Image.open(BytesIO(row[key]["bytes"])) as image:
                        if image.size != (256, 256):
                            raise ValueError("Mirror crop is not native 256 pixels")
                        if key != "label" and image.mode != "RGB":
                            raise ValueError("Mirror temporal image is not RGB")
                        images[key].append(np.array(image))
            seam, viable = check_layout(images["imageA"], images["imageB"])
            seam_errors.append(seam)
            consistent += viable
            a, b, mask = (assemble(images[key]) for key in ROLES)
            fingerprints.append(pair_fingerprint(a, b))
            if split == "test":
                row = save_pair(out, f"test-{index:05d}", [png(array) for array in (a, b, mask)], 512, str(index))
                row["crop_ids"] = [4 * index + i for i in LAYOUT]
                test_rows.append(row)
        all_fingerprints[split] = np.stack(fingerprints)
        audit[split] = {"native_group_count": count, "layout_best_count": consistent,
                        "mean_seam_intensity_error": float(np.mean(seam_errors)), "source_sha256": digest}
    if audit["test"]["layout_best_count"] != 120:
        raise ValueError("Expected unambiguous mirror test ordering before stitching")
    external = np.concatenate([all_fingerprints["train"], all_fingerprints["val"]])
    nearest = [float(np.abs(external - patch).mean(axis=(1, 2, 3, 4)).min()) for patch in all_fingerprints["test"]]
    duplicates = Counter((row["sha256"]["before"], row["sha256"]["after"]) for row in test_rows)
    source = {"url": "https://huggingface.co/datasets/ericyu/CLCD_Cropped_256", "revision": REVISION,
              "representation": "Reassembled published 256x256 JPEG crops and corresponding masks without interpolation during reconstruction.",
              "layout_tl_tr_bl_br": list(LAYOUT), "seam_and_split_audit": audit,
              "nearest_other_split_pair_16px_mean_absolute_rgb_distance": nearest,
              "cross_split_pairs_with_thumbnail_mae_below_3": sum(score < 3 for score in nearest)}
    write_json(out / "manifest.json", {"dataset": "clcd", "task": "cropland_change", "source": source, "split": "test",
               "source_pairs": 120, "sample_count": len(test_rows), "native_size": 512,
               "duplicate_image_pairs": sum(n - 1 for n in duplicates.values()),
               "sampling": "All mirror test groups after fixed numeric 2x2 reconstruction",
               "split_limit": "Mirror split and JPEG pixel encoding; original CLCD archive identities and exact checkpoint training overlap are not verified.",
               "labels": {"0": "background", "1": "cropland change"}, "pairs": test_rows})
    print(out / "manifest.json", flush=True)


if __name__ == "__main__":
    main()
