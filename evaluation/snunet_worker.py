"""SNUNet C16 append-only extension; measurement loop copied from frozen worker."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import importlib.metadata
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from .core import (ROOT, EXPECTED_TEST_LIST_SHA256, assert_identity, digest_json,
                   finalize, load_chunks, read_json, save_chunk, score_prediction,
                   sha256_file, validate_prediction, write_json)

from .extend_snunet import FROZEN_PROTOCOL_SHA

MODEL_NAMES = ("snunet",)
DEFAULT_WEIGHTS = {"snunet": ["algorithms/snunet/checkpoints/snunet_levir_c16.pth"]}
CLASS_NAMES = {"snunet": "SNUNet"}
PROFILE = "levir_c16"
EXPECTED_WEIGHT_SHA = "314d74b0b16261e6d0917b995673de660c7b13e02e475aeec019dca9e98ef671"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def git_value(*args):
    result = subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def source_record(model):
    base = ROOT / "algorithms" / model
    paths = {base / "inference.py"}
    for directory in (base / "models", base / "config"):
        if directory.exists():
            paths.update(path for path in directory.rglob("*") if path.is_file() and path.suffix in (".py", ".json"))
    for name in ("upstream_manifest.json", "source.json", "opencd_source.json"):
        if (base / name).is_file():
            paths.add(base / name)
    return {str(path.relative_to(ROOT)).replace("\\", "/"): sha256_file(path) for path in sorted(paths)}


def image_path(manifest, info, kind):
    return Path(info["paths"][kind]) if "paths" in info else Path(manifest["data_root"]) / "test" / kind / info["name"]


def load_prepared(directory, suite):
    protocol = read_json(directory / "protocol.json")
    if digest_json(protocol) != FROZEN_PROTOCOL_SHA:
        raise ValueError("Must use the unchanged frozen four-model protocol")
    if protocol["dataset"]["test_list_sha256"] != EXPECTED_TEST_LIST_SHA256:
        raise ValueError("Prepared protocol does not use the fixed official test list")
    if sha256_file(protocol["dataset"]["test_list"]) != EXPECTED_TEST_LIST_SHA256:
        raise ValueError("Official test list has changed since preparation")
    definition = protocol["suites"][suite]
    manifest = read_json(directory / definition["manifest"])
    if digest_json(manifest) != definition["manifest_sha256"] or manifest["pairs"] != definition["pairs"]:
        raise ValueError("Prepared manifest differs from the frozen protocol")
    infos = manifest["images"]
    if len(infos) != definition["pairs"] or [item["index"] for item in infos] != list(range(len(infos))):
        raise ValueError("Manifest count/indices invalid")
    for index, info in enumerate(infos):
        for kind in ("A", "B", "label"):
            if sha256_file(image_path(manifest, info, kind)) != info["sha256"][kind]:
                raise ValueError(f"Prepared image changed: {info['name']} {kind}")
        if (index + 1) % 500 == 0:
            print(f"INPUT HASHES {index + 1}/{len(infos)}", flush=True)
    return protocol, manifest


def package_versions():
    versions = {}
    for name in ("numpy", "Pillow", "torch", "torchvision", "timm", "einops", "scipy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def configure_torch():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for measured evaluation; no silent CPU fallback")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    return torch


def environment_record(torch):
    props = torch.cuda.get_device_properties(0)
    return {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "packages": package_versions(), "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "gpu": props.name, "gpu_total_memory_bytes": props.total_memory,
            "gpu_capability": list(torch.cuda.get_device_capability(0)), "device": "cuda:0",
            "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
            "batch_size": 1, "dtype": "float32", "seed": 0, "tf32": False, "cudnn_benchmark": False,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def make_identity(args, protocol, weight_paths):
    return {"schema_version": 1, "model": args.model, "suite": args.suite,
            "protocol_sha256": digest_json(protocol), "model_source_sha256": source_record(args.model),
            "evaluation_source_sha256": {name: sha256_file(ROOT / "evaluation" / name) for name in ("core.py", "prepare.py", "worker.py", "snunet_worker.py", "extend_snunet.py")},
            "weights": [{"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)} for path in weight_paths],
            "deployment": {"profile": PROFILE, "supplement_sha256": sha256_file(args.prepared.resolve().parent / "snunet_deployment.json")},
            "seed": 0, "checkpoint_selection": "predeclared LEVIR checkpoint; no test-label tuning"}


def memory(torch):
    return {"peak_allocated_gpu_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_gpu_mib": torch.cuda.max_memory_reserved() / 2**20}


def ensure_eval_fp32(model):
    import torch
    modules = [getattr(model, name) for name in ("model", "diffusion", "head") if hasattr(model, name)]
    if not modules:
        raise ValueError("No detector modules found for eval/FP32 validation")
    for module in modules:
        if module.training or any(child.training for child in module.modules()):
            raise ValueError("Detector is not entirely in eval mode")
        for tensor in list(module.parameters()) + list(module.buffers()):
            if tensor.is_floating_point() and tensor.dtype != torch.float32:
                raise ValueError("Non-FP32 floating model state")
            if tensor.device.type != "cuda":
                raise ValueError("Model state is not on CUDA")


def run(args):
    prepared = args.prepared.resolve()
    output = (args.output or prepared.parent / args.suite / args.model).resolve()
    protocol, manifest = load_prepared(prepared, args.suite)
    paths = [Path(path).resolve() for path in (args.weight or [ROOT / name for name in DEFAULT_WEIGHTS[args.model]])]
    if len(paths) != (2 if args.model == "ddpm_cd" else 1):
        raise ValueError("Pass two --weight values (diffusion,head) for DDPM, one for other models")
    if len(paths) != 1 or sha256_file(paths[0]) != EXPECTED_WEIGHT_SHA:
        raise ValueError("This extension is pinned to the selected converted LEVIR C16 checkpoint")
    identity = make_identity(args, protocol, paths)
    if args.check_only:
        print("CPU PRECHECK PASS " + digest_json(identity), flush=True)
        return
    torch = configure_torch()
    identity["environment"] = environment_record(torch)
    infos = manifest["images"]
    output.mkdir(parents=True, exist_ok=True)
    identity_path = output / "identity.json"
    if identity_path.exists():
        if not args.resume:
            raise ValueError("Output already has an identity; use --resume or a new output directory")
        assert_identity(read_json(identity_path), identity)
    else:
        if any((output / "chunks").glob("chunk_*.json")):
            raise ValueError("Chunks exist without an identity; refusing ambiguous recovery")
        write_json(identity_path, identity)
        write_json(output / "protocol.json", protocol)
    identity_hash = digest_json(identity)
    rows, masks = load_chunks(output / "chunks", identity_hash, infos)
    sessions = read_json(output / "sessions.json") if (output / "sessions.json").exists() else []
    if len(rows) == len(infos):
        result = finalize(output, identity, protocol, rows, masks, sessions)
        print(f"ALREADY COMPLETE {args.model} {args.suite} IoU={result['summary']['iou']:.6f}", flush=True)
        return
    session = {"started_utc": utc_now(), "resumed_at_index": len(rows), "project_head": git_value("rev-parse", "HEAD"),
               "model_last_commit": git_value("log", "-1", "--format=%H", "--", f"algorithms/{args.model}"),
               "source_branch_tip": git_value("rev-parse", f"origin/feat/{'ddpm-cd' if args.model == 'ddpm_cd' else args.model}-tool"),
               "status": "LOADING"}
    sessions.append(session)
    write_json(output / "sessions.json", sessions)
    start_session = time.perf_counter()
    try:
        print(f"LOADING {args.model}; resumed {len(rows)}/{len(infos)}; identity={identity_hash}", flush=True)
        start = time.perf_counter()
        module = importlib.import_module(f"algorithms.{args.model}.inference")
        factory = getattr(module, CLASS_NAMES[args.model])
        model = factory(*paths, device="cuda", profile=PROFILE)
        torch.cuda.synchronize()
        session["loading_seconds_excluding_hashes"] = time.perf_counter() - start
        session["upstream_commit"] = model.upstream_commit
        session["profile"] = PROFILE
        session["model_configuration"] = getattr(model, "configuration", None)
        ensure_eval_fp32(model)
        # Only paths enter the detector; no label arrays, group metadata or metrics.
        before, after = (str(image_path(manifest, infos[0], kind)) for kind in ("A", "B"))
        start = time.perf_counter()
        for _ in range(3):
            validate_prediction(model.detect(before, after))
        torch.cuda.synchronize()
        session["warmup_seconds"] = time.perf_counter() - start
        torch.cuda.reset_peak_memory_stats()
        session["status"] = "RUNNING"
        write_json(output / "sessions.json", sessions)
        pending_rows, pending_masks = [], []
        for index in range(len(rows), len(infos)):
            info = infos[index]
            before, after = (str(image_path(manifest, info, kind)) for kind in ("A", "B"))
            torch.cuda.synchronize()
            started = time.perf_counter()
            raw_prediction = model.detect(before, after)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            pred = validate_prediction(raw_prediction)
            with Image.open(image_path(manifest, info, "label")) as image:
                labels = np.asarray(image)[:, :, 0].copy()
            row = score_prediction(pred, labels, info, elapsed)
            pending_rows.append(row)
            pending_masks.append(pred.copy())
            if len(pending_rows) >= args.chunk_size or index + 1 == len(infos):
                save_chunk(output / "chunks", identity_hash, pending_rows, pending_masks)
                rows.extend(pending_rows)
                masks.extend(pending_masks)
                pending_rows, pending_masks = [], []
                session.update(memory(torch), completed_index=index + 1)
                write_json(output / "sessions.json", sessions)
                write_json(output / "status.json", {"status": "RUNNING", "completed_pairs": len(rows), "total_pairs": len(infos), "updated_utc": utc_now()})
                print(f"CHECKPOINT {args.model} {args.suite} {len(rows)}/{len(infos)}", flush=True)
        session.update(memory(torch), status="COMPLETE", finished_utc=utc_now(), wall_seconds=time.perf_counter() - start_session)
        write_json(output / "sessions.json", sessions)
        result = finalize(output, identity, protocol, rows, masks, sessions)
        write_json(output / "status.json", {"status": "COMPLETE", "completed_pairs": len(rows), "updated_utc": utc_now()})
        print(f"COMPLETE {args.model} {args.suite} IoU={result['summary']['iou']:.6f} F1={result['summary']['f1']:.6f} {output}", flush=True)
    except BaseException as error:
        session.update(status="INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED",
                       error=type(error).__name__ + ": " + str(error), finished_utc=utc_now(),
                       wall_seconds=time.perf_counter() - start_session, **memory(torch))
        write_json(output / "sessions.json", sessions)
        write_json(output / "status.json", {"status": session["status"], "completed_pairs": len(rows), "error": session["error"], "updated_utc": utc_now()})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--suite", choices=("clean", "stress"), default="clean")
    parser.add_argument("--prepared", type=Path, default=ROOT / "work/snunet-unified-eval-20261123/prepared")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--weight", action="append", help="Optional path to the same pinned LEVIR C16 checkpoint")
    parser.add_argument("--chunk-size", type=int, default=25)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="CPU verify prepared data, source and weights, then exit")
    args = parser.parse_args()
    if not 1 <= args.chunk_size <= 1929:
        parser.error("--chunk-size must be 1..1929")
    run(args)


if __name__ == "__main__":
    main()
