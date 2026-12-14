"""Fresh serial 60-pair cost audit; preserve full-pass latency outliers separately."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .core import ROOT, MODEL_NAMES, digest_json, read_json, validate_prediction, write_json
from .worker import (CLASS_NAMES, DEFAULT_WEIGHTS, configure_torch, ensure_eval_fp32,
                     environment_record, image_path, load_prepared, source_record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES)
    parser.add_argument("--base", type=Path, default=ROOT / "work/model-suitability-eval-20261122")
    args = parser.parse_args()
    base = args.base.resolve()
    if args.model is None:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
        logs = base / "benchmark/logs"
        logs.mkdir(parents=True, exist_ok=True)
        for model in MODEL_NAMES:
            with (logs / f"{model}.stdout.log").open("w", encoding="utf-8") as out, (logs / f"{model}.stderr.log").open("w", encoding="utf-8") as err:
                result = subprocess.run([sys.executable, "-B", "-m", "evaluation.benchmark", "--model", model, "--base", str(base)],
                                        cwd=ROOT, env=env, stdout=out, stderr=err,
                                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            if result.returncode:
                raise RuntimeError(f"Cost audit failed for {model}; see {logs}")
            print("COST AUDIT COMPLETE " + model, flush=True)
        return
    model_name = args.model
    target = base / "benchmark" / (model_name + ".json")
    if target.exists():
        raise ValueError("Choose a new output directory; do not silently replace a measured cost audit")
    protocol, manifest = load_prepared(base / "prepared", "clean")
    selected = set(protocol["suites"]["stress"]["clean_reference_names"])
    infos = [row for row in manifest["images"] if row["name"] in selected]
    assert len(infos) == 60
    original = read_json(base / "clean" / model_name / "metrics.json")
    if original["status"] != "COMPLETE" or original["identity"]["model_source_sha256"] != source_record(model_name):
        raise ValueError("Source/accuracy identity is incomplete or changed")
    with np.load(base / "clean" / model_name / "predictions.npz", allow_pickle=False) as saved:
        all_names = saved["names"].tolist()
        saved_masks = saved["masks"]
        reference = {name: saved_masks[all_names.index(name)].copy() for name in selected}
        del saved_masks
    torch = configure_torch()
    if digest_json(environment_record(torch)) != digest_json(original["identity"]["environment"]):
        raise ValueError("Cost audit runtime differs from original accuracy runtime")
    module = importlib.import_module(f"algorithms.{model_name}.inference")
    paths = [ROOT / path for path in DEFAULT_WEIGHTS[model_name]]
    start = time.perf_counter()
    detector = getattr(module, CLASS_NAMES[model_name])(*paths, device="cuda", **({"seed": 0} if model_name == "ddpm_cd" else {}))
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start
    ensure_eval_fp32(detector)
    paths0 = [str(image_path(manifest, infos[0], kind)) for kind in ("A", "B")]
    for _ in range(3):
        validate_prediction(detector.detect(*paths0))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rows = []
    started = datetime.now(timezone.utc).isoformat()
    for info in infos:
        a, b = [str(image_path(manifest, info, kind)) for kind in ("A", "B")]
        torch.cuda.synchronize()
        start = time.perf_counter()
        raw = detector.detect(a, b)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        mask = validate_prediction(raw)
        if not np.array_equal(mask, reference[info["name"]]):
            raise ValueError("Repeated inference differs from accuracy mask: " + info["name"])
        rows.append(dict(name=info["name"], elapsed_seconds=elapsed, matches_full_pass=True))
    values = np.asarray([row["elapsed_seconds"] for row in rows]) * 1000
    record = dict(model=model_name, protocol_sha256=digest_json(protocol), selection="Same predeclared clean60 as stress reference, original order; one measured pass, three warmups; no latency filtering",
                  started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(), pairs=60,
                  mean_ms=float(values.mean()), median_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95)), max_ms=float(values.max()),
                  load_seconds=load_seconds, all_masks_equal_full_pass=True,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20, environment=environment_record(torch), rows=rows,
                  source_sha256=source_record(model_name), accuracy_identity_sha256=digest_json(original["identity"]),
                  reason="Full DDPM pass contained one 2661.44s elapsed-time outlier. All raw times are retained. This common fresh60 audit compares active execution costs; it does not replace accuracy evaluation or filter observed timings.")
    write_json(target, record)
    print(f"{model_name} mean={values.mean():.3f}ms median={np.median(values):.3f}ms p95={np.percentile(values,95):.3f}ms", flush=True)


if __name__ == "__main__":
    main()
