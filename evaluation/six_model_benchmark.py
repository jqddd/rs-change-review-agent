"""Fresh serial six-model audit including the original MCI full-resident deployment."""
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

from .core import ROOT, digest_json, read_json, sha256_file, validate_prediction, write_json
from .worker import (CLASS_NAMES, DEFAULT_WEIGHTS, configure_torch, ensure_eval_fp32,
                     environment_record, image_path)
from .snunet_worker import (CLASS_NAMES as SNUNET_CLASSES, DEFAULT_WEIGHTS as SNUNET_WEIGHTS,
                           PROFILE, EXPECTED_WEIGHT_SHA, load_prepared, source_record as base_source_record)
from .extend_snunet import FROZEN_PROTOCOL_SHA
from .extend_mci import PROFILE as MCI_PROFILE, EXPECTED_WEIGHT_SHA as MCI_WEIGHT_SHA
from .mci_adapter import MCI, source_record_mci

MODEL_NAMES = ("ddpm_cd", "changeformer", "bit", "tinycd", "snunet", "mci")
WEIGHTS = dict(DEFAULT_WEIGHTS, **SNUNET_WEIGHTS, mci=["Multi_change/models_ckpt/MCI_model.pth"])
CLASSES = dict(CLASS_NAMES, **SNUNET_CLASSES)


def entry_sources():
    return {name: sha256_file(ROOT / "evaluation" / name) for name in
            ("core.py", "worker.py", "prepare.py", "extend_snunet.py", "snunet_worker.py", "extend_mci.py", "mci_worker.py", "mci_adapter.py", "six_model_benchmark.py")}


def source_record(model_name):
    return source_record_mci() if model_name == "mci" else base_source_record(model_name)


def verify_accuracy(original, model_name, protocol_sha, paths, directory):
    """Fail before timing if source, checkpoint or persisted accuracy changed."""
    identity = original["identity"]
    if (original["status"] != "COMPLETE" or identity["model"] != model_name or identity["suite"] != "clean"
            or identity["protocol_sha256"] != protocol_sha
            or identity["model_source_sha256"] != source_record(model_name)):
        raise ValueError("Source/protocol/accuracy identity is incomplete or changed")
    if len(paths) != len(identity["weights"]):
        raise ValueError("Checkpoint count changed")
    for path, recorded in zip(paths, identity["weights"]):
        if path.stat().st_size != recorded["bytes"] or sha256_file(path) != recorded["sha256"]:
            raise ValueError("Checkpoint changed since accuracy evaluation: " + str(path))
    if model_name == "snunet" and (identity.get("deployment", {}).get("profile") != PROFILE
                                   or identity["weights"][0]["sha256"] != EXPECTED_WEIGHT_SHA):
        raise ValueError("SNUNet cost audit must use the same selected LEVIR C16 deployment")
    if model_name in {"snunet", "mci"}:
        profile = MCI_PROFILE if model_name == "mci" else PROFILE
        weight_sha = MCI_WEIGHT_SHA if model_name == "mci" else EXPECTED_WEIGHT_SHA
        supplement = directory.parents[1] / (model_name + "_deployment.json")
        if (identity.get("deployment", {}).get("profile") != profile
                or identity["weights"][0]["sha256"] != weight_sha
                or sha256_file(supplement) != identity["deployment"]["supplement_sha256"]):
            raise ValueError("Deployment supplement/profile/weight changed: " + model_name)
    for name, digest in identity["evaluation_source_sha256"].items():
        if sha256_file(ROOT / "evaluation" / name) != digest:
            raise ValueError("Accuracy evaluator source changed: " + name)
    for name, key in (("predictions.npz", "predictions_sha256"), ("per_image.csv", "per_image_sha256")):
        if sha256_file(directory / name) != original[key]:
            raise ValueError("Accuracy output file changed: " + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES)
    parser.add_argument("--base", type=Path, default=ROOT / "work/mci-unified-eval-20261123")
    parser.add_argument("--audit-id")
    args = parser.parse_args()
    base = args.base.resolve()
    if args.model is None:
        audit_id = args.audit_id or "six-model-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
        logs = base / "benchmark/logs"
        logs.mkdir(parents=True, exist_ok=True)
        for model in MODEL_NAMES:
            with (logs / f"{model}.stdout.log").open("w", encoding="utf-8") as out, (logs / f"{model}.stderr.log").open("w", encoding="utf-8") as err:
                result = subprocess.run([sys.executable, "-B", "-m", "evaluation.six_model_benchmark", "--model", model,
                                         "--base", str(base), "--audit-id", audit_id], cwd=ROOT, env=env,
                                        stdout=out, stderr=err,
                                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            if result.returncode:
                raise RuntimeError(f"Cost audit failed for {model}; see {logs}")
            print("COST AUDIT COMPLETE " + model, flush=True)
        return
    if not args.audit_id:
        parser.error("Child measurements require one common --audit-id")
    model_name = args.model
    target = base / "benchmark" / (model_name + ".json")
    if target.exists():
        raise ValueError("Choose a new base; never overwrite a measured cost audit")
    protocol, manifest = load_prepared(base / "prepared", "clean")
    assert digest_json(protocol) == FROZEN_PROTOCOL_SHA
    selected = set(protocol["suites"]["stress"]["clean_reference_names"])
    infos = [row for row in manifest["images"] if row["name"] in selected]
    if len(infos) != 60 or len(selected) != 60:
        raise ValueError("Must measure the same fixed 60 input pairs")
    directory = base / "clean" / model_name
    original = read_json(directory / "metrics.json")
    paths = [ROOT / path for path in WEIGHTS[model_name]]
    verify_accuracy(original, model_name, FROZEN_PROTOCOL_SHA, paths, directory)
    with np.load(directory / "predictions.npz", allow_pickle=False) as saved:
        all_names = saved["names"].tolist()
        saved_masks = saved["masks"]
        if saved["protocol_sha256"].item() != FROZEN_PROTOCOL_SHA or saved["identity_sha256"].item() != digest_json(original["identity"]):
            raise ValueError("Accuracy mask archive identity changed")
        reference = {name: saved_masks[all_names.index(name)].copy() for name in selected}
        del saved_masks
    torch = configure_torch()
    if digest_json(environment_record(torch)) != digest_json(original["identity"]["environment"]):
        raise ValueError("Cost audit runtime differs from original accuracy runtime")
    module = importlib.import_module("evaluation.mci_adapter" if model_name == "mci" else f"algorithms.{model_name}.inference")
    kwargs = {"seed": 0} if model_name == "ddpm_cd" else {"profile": PROFILE} if model_name == "snunet" else {}
    start = time.perf_counter()
    detector = MCI(*paths, device="cuda") if model_name == "mci" else getattr(module, CLASSES[model_name])(*paths, device="cuda", **kwargs)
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
    record = dict(model=model_name, audit_id=args.audit_id, accuracy_base=str(base),
                  protocol_sha256=FROZEN_PROTOCOL_SHA,
                  selection="Same predeclared stratified clean60 as stress reference, original order; one measured pass, three warmups; no latency filtering",
                  started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(), pairs=60,
                  mean_ms=float(values.mean()), median_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95)), max_ms=float(values.max()),
                  load_seconds=load_seconds, all_masks_equal_full_pass=True,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20, environment=environment_record(torch), rows=rows,
                  source_sha256=source_record(model_name), accuracy_identity_sha256=digest_json(original["identity"]),
                  weights=original["identity"]["weights"], evaluation_source_sha256=entry_sources(),
                  profile=MCI_PROFILE if model_name == "mci" else PROFILE if model_name == "snunet" else None,
                  upstream_commit=getattr(detector, "upstream_commit", getattr(module, "UPSTREAM_COMMIT", None)),
                  model_configuration=getattr(detector, "configuration", None),
                  reason="Fresh common six-model cost audit. Old five-model accuracy is reused byte-for-byte; MCI accuracy is newly measured. MCI retains all caption modules on GPU but does not generate captions during detect timing. Raw full-pass timings are preserved separately. Stratified60 cost distribution is not an estimate of the full1929 workload distribution.")
    write_json(target, record)
    print(f"{model_name} mean={values.mean():.3f}ms median={np.median(values):.3f}ms p95={np.percentile(values,95):.3f}ms", flush=True)


if __name__ == "__main__":
    main()
