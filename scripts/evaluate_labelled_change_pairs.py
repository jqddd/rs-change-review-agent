"""Score one existing detector against a frozen public binary test-pair manifest."""
import argparse
from importlib import import_module
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
import torch

from evaluation.core import aggregate, counts, metrics, read_json, sha256_file, write_json

MODELS = {
    "tinycd": ("tinycd", "LEVIR-CD"),
    "tinycd_whu": ("tinycd_whu", "WHU-CD"),
    "changer": ("changer_s2looking", "S2Looking"),
    "changeformer_dsifn": ("changeformer_dsifn", "DSIFN-CD"),
    "snunet_cdd": ("snunet", "CDD"),
    "forest_chat": ("forest_change", "Forest-Change"),
    "bifa_dsifn": (None, "DSIFN-CD"),
    "bifa_sysu": (None, "SYSU-CD"),
    "bifa_clcd": (None, "CLCD"),
}
COMPATIBLE_MODELS = {
    "whu": {"tinycd", "tinycd_whu"},
    "s2looking": {"changer", "tinycd"},
    "dsifn": {"changeformer_dsifn", "bifa_dsifn", "bifa_sysu", "snunet_cdd"},
    "sysu": {"changeformer_dsifn", "bifa_sysu", "snunet_cdd"},
    "jl1trees": {"forest_chat"},
    "clcd": {"bifa_clcd"},
}


def load_backend(name, device):
    service_name, training_dataset = MODELS[name]
    if service_name:
        module = import_module(f"mcp_services.{service_name}.server")
        service = module.cdd if name == "snunet_cdd" else module.service
        weight, factory, (width, height) = service.weight_path, service.backend_factory, service.input_size
        if width != height:
            raise ValueError("Only square model windows are supported")
    else:
        from algorithms.bifa.inference import BiFADetector, PROFILES
        profile = name.removeprefix("bifa_")
        weight = ROOT / "RS-Weight" / "bifa" / f"{profile.upper()}.pth"
        _, width = PROFILES[profile]
        factory = lambda path, device: BiFADetector(path, device, profile)
    digest = sha256_file(weight)
    started = perf_counter()
    backend = factory(weight, device)
    if device == "cuda":
        torch.cuda.synchronize()
    provenance = {"weight_path": str(weight), "weight_sha256": digest, "training_dataset": training_dataset,
                  "model_input_size": width, "load_seconds": perf_counter() - started,
                  "device": str(backend.device)}
    return backend, provenance


def checked_prediction(backend, before, after, expected):
    mask = np.asarray(backend.detect(before, after))
    if mask.shape != (expected, expected) or not np.isin(mask, (0, 1)).all():
        raise ValueError("Backend did not return native {0,1} labels")
    return mask == 1


def predict(backend, before, after, native, window, temp):
    if native == window:
        return checked_prediction(backend, before, after, window)
    with Image.open(before) as a, Image.open(after) as b:
        result = np.zeros((native, native), dtype=bool)
        before_tile, after_tile = temp / "A.png", temp / "B.png"
        for y in range(0, native, window):
            for x in range(0, native, window):
                bbox = (x, y, x + window, y + window)
                a.crop(bbox).save(before_tile)
                b.crop(bbox).save(after_tile)
                result[y:y+window, x:x+window] = checked_prediction(backend, before_tile, after_tile, window)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "labelled-task-coverage")
    args = parser.parse_args()
    index = read_json(args.manifest)
    dataset, native = index["dataset"], index["native_size"]
    if index.get("split") != "test" or args.model not in COMPATIBLE_MODELS.get(dataset, ()):
        raise ValueError("Expected a test manifest and a model with the same target label semantics")
    if not index["pairs"] or index["sample_count"] != len(index["pairs"]):
        raise ValueError("No complete test set manifest")
    ids = [row["id"] for row in index["pairs"]]
    if len(set(ids)) != len(ids) or not all(re.fullmatch(r"test-[0-9]{5}", name) for name in ids):
        raise ValueError("Sample identifiers must be unique test IDs")
    torch.backends.cudnn.benchmark = False
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    backend, provenance = load_backend(args.model, args.device)
    window = provenance["model_input_size"]
    if window > native or native % window:
        raise ValueError("A model window must tile the source grid exactly without resizing")
    out = args.output.resolve() / f"{dataset}-{args.model}-{uuid4().hex[:8]}"
    masks = out / "predictions"
    masks.mkdir(parents=True)
    rows, no_change, positive = [], [], []
    with TemporaryDirectory(dir=out) as temp:
        for example in index["pairs"]:
            paths = {role: Path(example["files"][role]) for role in ("before", "after", "label")}
            for role, path in paths.items():
                if not path.is_absolute() or sha256_file(path) != example["sha256"][role]:
                    raise ValueError(f"{example['id']}: test file changed")
            with Image.open(paths["label"]) as image:
                labels = np.asarray(image)
            if labels.shape != (native, native) or not np.isin(labels, (0, 1)).all():
                raise ValueError(f"{example['id']}: invalid frozen reference mask")
            truth = labels == 1
            started = perf_counter()
            mask = predict(backend, paths["before"], paths["after"], native, window, Path(temp))
            if args.device == "cuda":
                torch.cuda.synchronize()
            seconds = perf_counter() - started
            path = masks / f"{example['id']}.png"
            Image.fromarray(mask.astype(np.uint8)).save(path)
            row = {**metrics(counts(mask, truth)), "id": example["id"], "source_id": example["source_id"],
                   "inference_seconds": seconds, "prediction_sha256": sha256_file(path)}
            rows.append(row)
            (positive if truth.any() else no_change).append(row)
            if len(rows) % 48 == 0:
                print(f"{dataset}/{args.model}: {len(rows)}/{index['sample_count']}", flush=True)
    summary = {"dataset": dataset, "model": args.model, "task": index["task"], "provenance": provenance,
               "source": index["source"], "input_manifest": str(args.manifest.resolve()),
               "manifest_sha256": sha256_file(args.manifest), "native_size": native,
               "protocol": "whole_image" if window == native else "native_nonoverlapping_windows_stitched_before_scoring",
               "tiles_per_pair": (native // window) ** 2,
               "sample_count": len(rows), "source_pairs": index["source_pairs"],
               "positive_pairs": len(positive), "duplicate_image_pairs": index["duplicate_image_pairs"],
               "scores": aggregate(rows), "positive_pair_scores": aggregate(positive), "negative_pair_scores": aggregate(no_change),
               "inference_seconds": sum(row["inference_seconds"] for row in rows),
               "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
               "split_limit": index["split_limit"]}
    write_json(out / "per_sample.json", rows)
    write_json(out / "summary.json", summary)
    print(out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
