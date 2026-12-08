"""Score the dNBR core on published paired NASA/IBM Burn Intensity chips."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import sys
from uuid import uuid4
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import rasterio
from PIL import Image

from algorithms.burn_change.inference import compute_dnbr
from evaluation.core import aggregate, counts, digest_json, read_json, sha256_file, write_json

DATA = ROOT / "RS-Dataset" / "Burn-Intensity"
SOURCE = "https://huggingface.co/datasets/ibm-nasa-geospatial/burn_intensity"
SIZES = {"pre": 298_416_082, "post": 297_628_904}
TAIL = 2**20


def prepare(count, manifest_path):
    from scripts.prepare_valais_review import extract_member

    revision = (DATA / "revision.txt").read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Expected a pinned dataset revision")
    dirs = {}
    for stage in SIZES:
        tail = DATA / f"{stage}-directory.bin"
        if tail.stat().st_size != TAIL:
            raise ValueError("Unexpected archive directory length")
        with ZipFile(tail) as archive:
            dirs[stage] = {Path(info.filename).name: info for info in archive.infolist()}
    cases = []
    for name in dirs["pre"].keys() & dirs["post"].keys():
        if name.startswith("HLS_") and f"BS_{name[4:]}" in dirs["post"]:
            match = re.fullmatch(r"HLS_([a-zA-Z0-9_-]+)_\d{4}_\d{4}\.tiff", name)
            if not match:
                raise ValueError(f"Unexpected paired scene name {name}")
            cases.append((name[4:], match[1]))
    case_order = sorted(cases, key=lambda pair: digest_json(["burn-intensity-v1", pair]))
    first, later, events = [], [], set()
    for pair in case_order:
        (later if pair[1] in events else first).append(pair)
        events.add(pair[1])
    if not 0 < count <= len(cases):
        raise ValueError("Invalid paired scene sample count")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    def download(pair):
        key, event = pair
        files = {}
        for stage, suffix in (("pre", "HLS"), ("post", "HLS"), ("post", "BS")):
            url = f"{SOURCE}/resolve/{revision}/{stage}.zip?download=true"
            entry = dirs[stage][f"{suffix}_{key}"]
            size = SIZES[stage]
            path = manifest_path.parent / f"{stage}-{suffix}-{key}"
            path.write_bytes(extract_member(entry, entry.header_offset + size - TAIL, size, url, None,
                                            max_member_bytes=8 * 2**20))
            files[f"{stage}-{suffix}"] = {"path": str(path), "sha256": sha256_file(path), "zip_crc32": f"{entry.CRC:08x}"}
        return {"case": key, "event": event, "files": files}

    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(download, (first + later)[:count]))
    write_json(manifest_path, {"source": SOURCE, "revision": revision, "available_paired_chips": len(cases),
                               "source_event_prefix_count": len(events), "rows": rows})
    print(manifest_path, flush=True)


def evaluate(manifest_path):
    manifest = read_json(manifest_path)
    policy = read_json(ROOT / "configs" / "policies" / "dnbr_research_v1.json")
    out = ROOT / "reports" / "labelled-task-coverage" / f"burn-intensity-dnbr-{uuid4().hex[:8]}"
    out.mkdir(parents=True)
    rows = []
    distributions = {code: [] for code in range(5)}
    for index, row in enumerate(manifest["rows"]):
        grids, images = set(), {}
        for role, file in row["files"].items():
            path = Path(file["path"])
            if sha256_file(path) != file["sha256"]:
                raise ValueError(f"Source raster changed: {path}")
            with rasterio.open(path) as source:
                if source.crs is None or source.shape != (224, 224):
                    raise ValueError(f"Unexpected source raster grid: {path}")
                grids.add((source.crs, source.transform, source.shape))
                images[role] = source.read([4, 6] if role.endswith("HLS") else [1], masked=True).astype(np.float64).filled(np.nan)
        if len(grids) != 1:
            raise ValueError(f"Date or label grid differs: {row['case']}")
        pre, post, label = (images[key] for key in ("pre-HLS", "post-HLS", "post-BS"))
        valid = np.isfinite(pre).all(axis=0) & np.isfinite(post).all(axis=0) & (pre > 0).all(axis=0) & (post > 0).all(axis=0)
        _, _, dnbr, valid = compute_dnbr(*pre, *post, valid)
        label = label[0]
        if not np.isin(label[np.isfinite(label)], (0, 1, 2, 3, 4)).all():
            raise ValueError(f"Unexpected burn severity label: {row['case']}")
        mask = valid & (dnbr >= policy["dnbr_threshold"])
        # This release uses 0 for no burn but also discusses zero-filled areas.
        # Report both the documented encoding and the sensitivity to omitting zeros.
        documented = valid & np.isfinite(label)
        nonzero = documented & (label >= 1)
        for code, samples in distributions.items():
            samples.append(dnbr[documented & (label == code)])
        path = out / f"{index:03d}-mask.png"
        Image.fromarray(np.where(valid, mask, 255).astype(np.uint8)).save(path)
        rows.append({"case": row["case"], "event": row["event"], "scored_pixels": int(documented.sum()),
                     "prediction_sha256": sha256_file(path),
                     "all_documented_classes": counts(mask[documented], label[documented] >= 2),
                     "known_nonzero_classes": counts(mask[nonzero], label[nonzero] >= 2)})
    medians = {}
    for code, parts in distributions.items():
        values = np.concatenate(parts)
        medians[str(code)] = float(np.median(values)) if values.size else None
    write_json(out / "per_sample.json", rows)
    write_json(out / "summary.json", {"dataset": "NASA/IBM Burn Intensity", "source": SOURCE,
               "manifest": str(manifest_path), "manifest_sha256": sha256_file(manifest_path),
               "event_prefix_count": len({row["event"] for row in rows}), "policy": policy,
               "scores": aggregate([row["all_documented_classes"] for row in rows]),
               "sensitivity_excluding_zero_label": aggregate([row["known_nonzero_classes"] for row in rows]),
               "median_dnbr_by_reference_class": medians,
               "scope": "Same-chip native 224 pre/post archives, joint positive source NIR/SWIR2, fixed 0.20 dNBR kernel. Classes 2–4 low or higher severity as positives.",
               "limit": "Archive provides TOA sample values and phase names. The assessment does not claim a surface-reflectance production manifest, exact acquisition dates or calibrated severity thresholds."})
    print(out / "summary.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--count", type=int, default=24)
    args = parser.parse_args()
    manifest = DATA / f"paired-{args.count}" / "manifest.json"
    if args.prepare:
        prepare(args.count, manifest)
    else:
        evaluate(manifest)
