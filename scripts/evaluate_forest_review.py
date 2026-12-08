"""Verify Forest-Chat on the 33 real Forest-Change publisher test pairs."""
import argparse
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from PIL import Image
import torch

from evaluation.core import aggregate, counts, metrics, read_json, sha256_file, write_json
from mcp_services.forest_change.server import service


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--output", type=Path, default=ROOT/"reports/cross-domain-review/forest")
    args = parser.parse_args()
    raw = ROOT/"RS-Dataset/Forest-Change/official-test"
    prepared = raw.parent/"prepared-test"
    manifest = read_json(raw/"manifest.json")
    by_name = {Path(row["path"]).parts[-2:]: row for row in manifest["files"]}
    names = sorted(name for kind, name in by_name if kind == "A")
    if len(names) != 33 or len(by_name) != 99:
        raise ValueError("Expected full 33-pair publisher test release")
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    backend = service.backend_factory(service.weight_path, args.device)
    if args.device == "cuda":
        torch.cuda.synchronize()
    load_seconds = perf_counter()-started
    output = args.output.resolve()/uuid4().hex[:10]
    output.mkdir(parents=True)
    rows = []
    for name in names:
        for kind in ("A", "B", "label"):
            original = raw/kind/name
            if sha256_file(original) != by_name[(kind, name)]["sha256"]:
                raise ValueError(f"Publisher sample checksum mismatch: {kind}/{name}")
            with Image.open(original) as image:
                values = np.asarray(image)
            if kind == "label":
                if values.ndim == 3:
                    if not np.all(values == values[..., :1]):
                        raise ValueError("Forest-Change label has differing channels")
                    values = values[..., 0]
                values = (values != 0).astype(np.uint8)
            expected = cv2.resize(values, (256, 256), interpolation=cv2.INTER_LINEAR)
            with Image.open(prepared/kind/name) as actual:
                observed = np.asarray(actual)
            if not np.array_equal(expected, observed):
                raise ValueError(f"Prepared pixels do not match declared source conversion: {kind}/{name}")
        label = observed == 1
        started = perf_counter()
        mask = backend.detect(prepared/"A"/name, prepared/"B"/name)
        if args.device == "cuda":
            torch.cuda.synchronize()
        inference_seconds = perf_counter()-started
        if mask.shape != label.shape or not np.isin(mask, (0, 1)).all():
            raise ValueError("ForestChat returned an invalid mask")
        prediction = output/name
        Image.fromarray(mask.astype(np.uint8)).save(prediction)
        rows.append({"name": name, **metrics(counts(mask == 1, label)),
                     "seconds": inference_seconds, "prediction_sha256": sha256_file(prediction)})
    write_json(output/"summary.json", {"dataset_id": "forest", "task_id": "T05",
               "scores": aggregate(rows), "per_pair": rows, "device": str(backend.device), "load_seconds": load_seconds,
               "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
               "checkpoint_sha256": sha256_file(service.weight_path), "source_manifest_sha256": sha256_file(raw/"manifest.json"),
               "scope": "Published 33 test pairs with verified 256 RGB8 offline preparation; geographic independence from training remains unverified",
               "source_url": "https://github.com/JamesBrockUoB/ForestChat"})
    print(output/"summary.json", flush=True)


if __name__ == "__main__":
    main()
