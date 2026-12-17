"""The seven already-checked original model protocols, one backend per process."""

from hashlib import file_digest
import json
from pathlib import Path
import runpy
import sys

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
ARCHIVE = ROOT / "week2/交付复验/盲验/batches/v2-f0db028-static"
D = HERE.parent
PATHS = {
    "R001": ("week4/peer-eval-1214/src/RS-Weight/tinycd/levir_best.pth",
             "743645b87199c96bd0c3271ae5df6f0918b3f1d84618dfb9396843ca08ee4a3e"),
    "X01": (str(ARCHIVE / "detectors/schanger/schanger_small_s2looking.pth"),
            "70fe41a9c0c58ac447cd69dfd863c48ae5902186bffc39ab96f99093057b184c"),
    "X02": (str(ARCHIVE / "detectors/schanger/schanger_small_levir_plus.pth"),
            "5a8e7bfa3222354d12a55e1f205c86f2e4199384be7e7b91aefbc07ca8408530"),
    "X03": (str(ARCHIVE / "detectors/french/best.pth"),
            "01fde316902691e7c97dfb468570611870f916de6e1e70aaf671caea10610eed"),
    "R031": ("mcp-guide/Multi_change/models_ckpt/MCI_model.pth",
             "34c6926342c40fdd6d50b43d50257cb46cb6b61763448de9ee551828a64b3eb9"),
    "B05": ("week3/M3M5联合实测/BANDON模型备选/bandon-tinycd.pth.tar",
            "bc9aadb02b165fa842b2e98f30ea6684ef924529ddd2557eaf8677c15ff1cea0"),
    "GZ": (str(D.parent / "F/incoming/BANDON/checkpoints/DMINet-GZ/best_ckpt.pt"),
           "bd66ea4ab8a1c733b4598721128ceeb2c567299fda302d87984f91ec0ca222f8"),
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def pinned(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Source or checkpoint digest mismatch: {path.name}")
    return path


def metadata(path):
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}


def schanger(backend, weight, torch):
    mode, suffix = ("s2looking", "s2looking") if backend == "X01" else ("levir-cd+", "levir_plus")
    candidate = ARCHIVE / "candidate"
    entry = pinned(candidate / "mcp_services/schanger/server.py",
                   "84b232b32177b857c6a2bc8beb35fa5e4df89df58a27003304df1b32fbe74c2f")
    checkout = weight.parent / "upstream"
    sys.path[:0] = [str(candidate), str(checkout)]
    from cd.SChanger import schanger_small
    from evaluation.evaluate import validate_normalization
    from mcp_services.schanger.server import read_tile

    norm_path = checkout / "evaluation/normalization" / f"{suffix}.json"
    norms = validate_normalization(json.loads(norm_path.read_bytes()))
    model = schanger_small(mode, pretrained=False)
    model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True)["state_dict"], strict=True)
    model.eval()

    def predict(before, after):
        output = model((read_tile(str(before), norms["A"]), read_tile(str(after), norms["B"])))
        if tuple(output.shape) != (1, 1, 256, 256) or not bool((output.isfinite() & (output >= 0) & (output <= 1)).all()):
            raise ValueError("Invalid SChanger probability grid")
        return (output[0, 0] > .5).to(torch.uint8).numpy()

    return predict, 1, {"entry": metadata(entry), "normalization": metadata(norm_path),
                        "network": metadata(checkout / "cd/SChanger.py"), "decision": "probability > 0.5"}


def mci(weight, torch):
    archive = ROOT / "week4/peer-eval-1214/src"
    upstream = ROOT / "mcp-guide"
    entry = archive / "mcp_services/mci_road/backend.py"
    sys.path[:0] = [str(archive), str(upstream)]
    from mcp_services.mci_road import backend

    if Path(backend.__file__).resolve() != entry:
        raise ValueError("Unexpected R031 adapter")
    backend.ROOT = upstream
    model = backend.RoadDetector(weight, device="cpu")

    def predict(before, after):
        output = model.predict_logits(before, after)
        if tuple(output.shape) != (1, 3, 256, 256) or not bool(torch.isfinite(output).all()):
            raise ValueError("Invalid MCI logits")
        return output[0].argmax(0).to(torch.uint8).numpy()

    return predict, 2, {"entry": metadata(entry), "loading": model.loading,
                        "decision": "argmax labels 0/1/2, building class 2"}


def bandon(weight, torch):
    prior = pinned(D / "run_b05_control.py", "65093c86412f9942658b0d7e70b6a5d03c2455608565a6449d2b54a58e53acab")
    entry = pinned(ROOT / "week3/BANDON-M5对比/扩展模型/run_bandon.py",
                   "0e17a5222a624adcb78944fb48df800eb713f6df8f09e303104c93ec509289b3")
    network = pinned(entry.parent / "资料/aitlas-2.0.2/aitlas/models/tinycd.py",
                     "225b9e8d71386c2ef6e82d7f361f8050f9c1d2bee3602dffe05ffce737c33abb")
    transform, _ = runpy.run_path(str(entry))["transforms"]()
    model = runpy.run_path(str(prior))["native_model"](network, weight, torch)

    def predict(before, after):
        frames = []
        for path in (before, after):
            with Image.open(path) as image:
                frames.append(transform(np.asarray(image))[None])
        logits = model(*frames)
        if tuple(logits.shape) != (1, 2, 256, 256) or not bool(torch.isfinite(logits).all()):
            raise ValueError("Invalid BANDON logits")
        return (torch.sigmoid(logits[0, 1]) >= .5).to(torch.uint8).numpy() * 255

    return predict, 255, {"entry": metadata(prior), "network": metadata(network),
                          "transforms": metadata(entry), "decision": "change-channel sigmoid >= 0.5"}


def gz(torch):
    from torchvision.transforms import functional as TF

    entry = pinned(D / "gz-dminet/probe.py", "77ec5a59bce1680525585cfa034ab6060adf8ba6f225710d332b8a4c55efe01f")
    model, tensor_count = runpy.run_path(str(entry))["strict_model"]()

    def predict(before, after):
        frames = []
        for path in (before, after):
            with Image.open(path) as image:
                frames.append(TF.normalize(TF.to_tensor(image), [.5] * 3, [.5] * 3)[None])
        heads = model(*frames)
        logits = heads[0] + heads[1]
        if tuple(logits.shape) != (1, 2, 256, 256) or not bool(torch.isfinite(logits).all()):
            raise ValueError("Invalid DMINet logits")
        return logits[0].argmax(0).to(torch.uint8).numpy() * 255

    return predict, 255, {"entry": metadata(entry), "matched_state_entries": tensor_count,
                          "decision": "sum two main heads, then argmax"}


def load(backend, torch):
    path, expected = PATHS[backend]
    weight = pinned(ROOT / path, expected)
    if backend in {"R001", "X03"}:
        from two_models import load as load_two

        predict, foreground, actual, info = load_two(backend, ROOT)
        if actual.resolve() != weight.resolve():
            raise ValueError("Adapter resolved another weight file")
    elif backend in {"X01", "X02"}:
        predict, foreground, info = schanger(backend, weight, torch)
    elif backend == "R031":
        predict, foreground, info = mci(weight, torch)
    elif backend == "B05":
        predict, foreground, info = bandon(weight, torch)
    else:
        predict, foreground, info = gz(torch)
    if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise ValueError("Backend changed single-thread CPU limits")
    return predict, foreground, {"weight": metadata(weight), **info}
