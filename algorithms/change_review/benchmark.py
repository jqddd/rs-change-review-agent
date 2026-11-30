"""Evaluate fixed settings on existing paired test tiles; no tuning or mask replacement."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from review import run


METHODS = ["sieve", "remove_specks", "fill_holes"]


def benchmark(samples):
    cases = []
    with TemporaryDirectory() as tmp:
        for folder in sorted(samples.glob("test_*")):
            if not (folder / "label.png").is_file():
                continue
            req = dict(mask=dict(path="tinycd_mask.png",foreground=255),
                       reference=dict(path="label.png",foreground=255),
                       fully_valid=True, methods=METHODS, size=16, connectivity=8)
            report = json.loads((run(req, folder, Path(tmp))/"report.json").read_text())
            cases.append(dict(tile=folder.name, baseline=report["baseline_vs_reference"],
                              candidates=report["candidates"]))
    if not cases:
        raise ValueError("No labeled test tiles")
    return cases


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("samples",type=Path)
    print(json.dumps(benchmark(p.parse_args().samples),indent=2))
