"""Evaluate original MCI segmentation logits on the frozen LEVIR-MCI test split."""
import argparse
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
import torch

from evaluation.core import digest_json, label_masks, read_json, semantic_metrics, sha256_file, write_json
from mcp_services.mci_road.server import service


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=ROOT / "work/model-suitability-eval-20261122/prepared")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/cross-domain-review/mci-semantic")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    manifest = read_json(args.prepared / "manifest.json")
    protocol = read_json(args.prepared / "protocol.json")["dataset"]
    if digest_json(manifest) != protocol["manifest_sha256"]:
        raise ValueError("Sample manifest does not match the frozen test protocol")
    data = Path(manifest["data_root"]) / "test"
    out = args.output.resolve() / uuid4().hex[:10]
    predictions = out / "predictions"
    predictions.mkdir(parents=True)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    backend = service.backend_factory(service.weight_path, args.device)
    if args.device == "cuda":
        torch.cuda.synchronize()
    load_seconds = perf_counter() - started
    confusion = np.zeros((3, 3), dtype=np.int64)
    recorded = []
    for index, row in enumerate(manifest["images"], 1):
        name = row["name"]
        files = {kind: data / kind / name for kind in ("A", "B", "label")}
        if any(sha256_file(path) != row["sha256"][kind] for kind, path in files.items()):
            raise ValueError(f"Input checksum mismatch: {name}")
        with Image.open(files["label"]) as image:
            labels = np.asarray(image)
        building, road = label_masks(labels[..., 0] if labels.ndim == 3 else labels)
        truth = 2 * building.astype(np.uint8) + road
        started = perf_counter()
        logits = backend.predict_logits(files["A"], files["B"]).detach().cpu().numpy()
        seconds = perf_counter() - started
        if logits.shape != (1, 3, 256, 256) or not np.isfinite(logits).all():
            raise ValueError(f"Invalid logits: {name}")
        prediction = logits.argmax(1)[0].astype(np.uint8)
        tile_confusion = np.bincount((3 * truth + prediction).ravel(), minlength=9).reshape(3, 3)
        confusion += tile_confusion
        path = predictions / name
        Image.fromarray(prediction).save(path)
        recorded.append({"name": name, "seconds": seconds, "confusion_gt_rows": tile_confusion.tolist(),
                         "prediction_sha256": sha256_file(path)})
        if index % 200 == 0:
            print(f"{index}/{len(manifest['images'])}", flush=True)
    write_json(out / "per_sample.json", recorded)
    write_json(out / "summary.json", {
        "dataset": "levir-mci", "samples": len(recorded), "source_protocol": protocol,
        "classes": {"0": "background", "1": "road", "2": "building"},
        "label_conversion": {"0": 0, "128": 1, "255": 2},
        "scores": semantic_metrics(confusion, [0, 1, 2]), "device": str(backend.device),
        "load_seconds": load_seconds, "total_inference_seconds": sum(row["seconds"] for row in recorded),
        "checkpoint_sha256": sha256_file(service.weight_path), "provenance": backend.provenance(),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
    })
    print(out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
