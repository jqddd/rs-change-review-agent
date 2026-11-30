"""Prepare a reproducible labeled building-review sample. Run with Pillow, numpy and pyarrow."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "s2looking": ("a1d9cb73093e54ff6c905ad9e6c642f2430aed892c6cd606b14f6325ab9b93fa",
                  "image_name", ("t1_image", "t2_image", "change_mask")),
    "fotbcd": ("8db492f36bb1b9ca0270058bd59cb20feb74565351d269e5be4a6c9509912a6f",
               "image_id", ("image_before", "image_after", "label")),
}


def demonstration_windows(images, found, counts, temp, quality, alignment):
    """Find the first passing positive/background windows, independent of detector predictions."""
    before, after, reference = images
    for y in range(0, before.height-255, 256):
        for x in range(0, before.width-255, 256):
            box = (x, y, x+256, y+256)
            kind = "demo_positive" if reference.crop(box).getbbox() else "demo_background"
            if kind in found:
                continue
            a, b = temp / "A.png", temp / "B.png"
            before.crop(box).save(a)
            after.crop(box).save(b)
            if quality.inspect(str(a), str(b))["heuristic_flags"]:
                status = "quality"
            else:
                status = alignment.inspect(a,b)["status"]
            counts[status] = counts.get(status, 0) + 1
            if status == "aligned":
                found.add(kind)
                yield kind, box
                if len(found) == 2:
                    return


def samples(source_dir, destination, demo=False):
    entries = []
    screens = {}
    if demo:
        sys.path.insert(0, str(ROOT))
        from algorithms.image_quality.inference import ImageQualityInspector
        from algorithms.registration.inference import AlignmentInspector
        quality, alignment = ImageQualityInspector(), AlignmentInspector()

    def save(dataset, source_id, label, images, box):
        folder = destination / f"{len(entries):03d}"
        folder.mkdir(parents=True, exist_ok=True)
        for name, image in zip(("A", "B", "reference"), images):
            (image.crop(box) if box else image).save(folder / f"{name}.png")
        entries.append(dict(folder=folder.name, dataset=dataset, source_id=str(source_id),
                            kind=label, box=box))

    for dataset, (checksum, identifier, columns) in SOURCES.items():
        shard = source_dir / f"{dataset}.parquet"
        with shard.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != checksum:
                raise ValueError(f"Checksum mismatch: {shard}")
        rows = next(pq.ParquetFile(shard).iter_batches(batch_size=36 if demo else 4)).to_pylist()
        found = set()
        screens[dataset] = {}
        for index, row in enumerate(rows):
            if demo and index < 4:
                continue
            images = [Image.open(io.BytesIO(row[c]["bytes"])) for c in columns]
            before, after, reference = images
            if (before.mode, after.mode, reference.mode) != ("RGB", "RGB", "L") or len({i.size for i in images}) != 1:
                raise ValueError("Expected matching RGB pairs and single-band labels")
            values = np.asarray(reference)
            if not np.isin(values, (0, 255)).all():
                raise ValueError("Unexpected ground-truth label encoding")
            if demo:
                with TemporaryDirectory() as temp:
                    for kind, box in demonstration_windows(images, found, screens[dataset], Path(temp), quality, alignment):
                        save(dataset, row[identifier], kind, images, box)
                if len(found) == 2:
                    break
                continue
            width, height = before.size
            windows = [(x, y, x+256, y+256) for y in range(0, height-255, 256)
                       for x in range(0, width-255, 256)]
            def positives(box):
                x, y, right, bottom = box
                return np.count_nonzero(values[y:bottom, x:right])
            ordered = sorted(windows, key=positives)
            for kind, box in (("min", ordered[0]), ("max", ordered[-1])):
                save(dataset, row[identifier], kind, images, box)
            if index == 0:
                save(dataset, row[identifier], "native_size", images, None)
    destination.mkdir(parents=True, exist_ok=True)
    if demo:
        (destination/"screen.json").write_text(json.dumps(screens, indent=2), encoding="utf-8")
    else:
        baseline = ROOT / "algorithms/bit/samples"
        name = "test_77_0512_0256.png"
        save("levir", name, "baseline", [Image.open(baseline / c / name) for c in ("A", "B", "label")], None)
    (destination / "manifest.json").write_text(json.dumps(entries, indent=2), encoding="utf-8")
    print(f"{len(entries)} cases prepared in {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=ROOT / "RS-Dataset/cross-set")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--demo", action="store_true", help="Screen separate test rows 4..35 for feasible demonstrations")
    args = parser.parse_args()
    default = "mcp-dataset-demo-fixtures" if args.demo else "mcp-dataset-fixtures"
    samples(args.sources, args.out or ROOT / "outputs" / default, args.demo)
