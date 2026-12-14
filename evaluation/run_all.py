"""Run isolated GPU workers serially, with optional handoff from a running DDPM job."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import time

from .core import ROOT, MODEL_NAMES, read_json, write_json


def complete(path, pairs):
    if not path.is_file():
        return False
    record = read_json(path)
    return record.get("status") == "COMPLETE" and record["summary"]["image_count"] == pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=ROOT / "work/model-suitability-eval-20261122/prepared")
    parser.add_argument("--wait-for-ddpm-clean", action="store_true",
                        help="Handoff only: wait for an already running clean DDPM worker, never start a second one")
    args = parser.parse_args()
    prepared = args.prepared.resolve()
    base = prepared.parent
    logs = base / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    temp = base / "temp"
    temp.mkdir(exist_ok=True)
    env.update(TEMP=str(temp), TMP=str(temp))
    if args.wait_for_ddpm_clean:
        deadline = time.monotonic() + 10800
        target = base / "clean/ddpm_cd"
        while not complete(target / "metrics.json", 1929):
            state = read_json(target / "status.json") if (target / "status.json").exists() else {}
            if state.get("status") in {"FAILED", "INTERRUPTED"}:
                raise RuntimeError("Existing DDPM worker stopped: " + str(state))
            if time.monotonic() > deadline:
                raise TimeoutError("Existing DDPM worker did not finish in three hours")
            time.sleep(2)
    jobs = [(model, suite) for suite in ("clean", "stress") for model in MODEL_NAMES]
    events = []
    for model, suite in jobs:
        if args.wait_for_ddpm_clean and (model, suite) == ("ddpm_cd", "clean"):
            events.append(dict(model=model, suite=suite, status="COMPLETE_EXTERNAL_HANDOFF"))
            continue
        stem = f"{suite}_{model}"
        command = [sys.executable, "-B", "-m", "evaluation.worker", "--model", model,
                   "--suite", suite, "--prepared", str(prepared), "--resume"]
        started = datetime.now(timezone.utc).isoformat()
        print(f"RUNNING {stem}", flush=True)
        with (logs / f"{stem}.stdout.log").open("w", encoding="utf-8") as out, \
                (logs / f"{stem}.stderr.log").open("w", encoding="utf-8") as err:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=out, stderr=err,
                                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        pairs = 1929 if suite == "clean" else 180
        success = result.returncode == 0 and complete(base / suite / model / "metrics.json", pairs)
        events.append(dict(model=model, suite=suite, started_utc=started, returncode=result.returncode,
                           status="COMPLETE" if success else "FAILED"))
        write_json(base / "runner.json", events)
        if not success:
            raise RuntimeError(f"Worker failed: {stem}; see {logs}")
        print(f"COMPLETE {stem}", flush=True)
    print("ALL EIGHT MODEL/SUITE RUNS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
