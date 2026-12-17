"""Reuse published RoMa assets from the first trial, with no inference changes upstream."""

from pathlib import Path
import runpy
import sys

import torch


def load_roma(options, source_at):
    root = Path(__file__).resolve().parents[3]
    previous = root / "week3/近期配准实测/RoMa"
    frozen = runpy.run_path(str(previous / "run.py"))
    source = frozen["SOURCES"]
    source_at(source, frozen["RUNTIME"]["source_commit"])
    sys.path.insert(0, str(source))
    from romatch import roma_outdoor

    def read(name):
        path = previous / "upstream" / name
        if frozen["digest"](path) != frozen["WEIGHTS"][name]:
            raise RuntimeError(f"Unexpected model weight digest: {name}")
        return torch.load(path, weights_only=True, map_location="cpu", mmap=True)

    net = roma_outdoor(device=torch.device("cpu"), weights=read("roma_outdoor.pth"),
                       dinov2_weights=read("dinov2_vitl14_pretrain.pth"), **options).eval()
    return net, dict(source_commit=frozen["RUNTIME"]["source_commit"], weights=frozen["WEIGHTS"])
