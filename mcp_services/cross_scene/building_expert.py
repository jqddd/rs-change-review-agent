"""Offline, CPU-only MCP adapter for the two approved upstream building experts.

The host fixes the interpreter, adapter, upstream code, weights and output
directory. No model, dependency or example tiles are downloaded by this tool.
"""
from functools import lru_cache
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sys

_SCHANGER = "5168d1eb71651c4c2e0a68b0c1db986771930b360e2b9cb55b012f965626739a"
_NORMALIZATION = "b9ceffd3d9f0e0c336299dca05ef915cb729c945a97964cdeac01ff3f64f58a3"
_HYBRID = "cacddf945e3e4f4f052aa9d8c9ad0da64ce7cd429699190608380b5b73035515"
ADAPTERS = {"schanger": "SCHANGER_OUTPUT", "fotbcd_hybridsiam": "FOTBCD_OUTPUT"}


def _local(value):
    path = Path(value)
    if not path.is_absolute() or path.drive.startswith("\\\\"):
        raise ValueError("Absolute local paths required")
    return path.resolve(strict=True)


def _verified(path, expected):
    data = _local(path).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("Upstream source or normalization changed")
    return data


def assets(name, env):
    if name == "schanger":
        home = _local(env["SCHANGER_HOME"])
        source = home / "upstream" / "cd" / "SChanger.py"
        norms = home / "upstream" / "evaluation" / "normalization" / "s2looking.json"
        stats = json.loads(_verified(norms, _NORMALIZATION))
        return (_local(home / "schanger_small_s2looking.pth"), _verified(source, _SCHANGER),
                [stats[k] for k in ("A", "B")])
    if name == "fotbcd_hybridsiam":
        source = _local(env["FOTBCD_SOURCE"]) / "model.py"
        stats = {"means": [0.485, 0.456, 0.406], "stds": [0.229, 0.224, 0.225]}
        return _local(env["FOTBCD_WEIGHTS"]), _verified(source, _HYBRID), [stats, stats]
    raise ValueError("Unknown expert")


@lru_cache(maxsize=1)
def _loaded(name, expected):
    import torch

    torch.set_num_threads(1)
    weight, code, stats = assets(name, os.environ)
    with weight.open("rb") as file:
        if file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError("Unexpected checkpoint")
    # Compile only the exact source bytes checked above. Do not import an
    # adjacent package, cached bytecode or a module chosen by the request.
    upstream = {"__name__": "approved_building_model"}
    exec(compile(code, "<approved_building_model>", "exec"), upstream)
    if name == "schanger":
        model = upstream["schanger_small"]("s2looking", pretrained=False)
        state = torch.load(weight, map_location="cpu", weights_only=True)["state_dict"]
    else:
        model = upstream["HybridChangeDetector"](pretrained=False, freeze_vit=True)
        state = torch.load(weight, map_location="cpu", weights_only=True, mmap=True)
        state = state.get("model", state)
    model.load_state_dict(state, strict=True)
    return model.eval(), stats


def _tile(path, norm):
    import numpy as np
    from PIL import Image
    import torch

    with Image.open(_local(path)) as image:
        if (image.size != (256, 256) or image.mode != "RGB" or getattr(image, "n_frames", 1) != 1
                or "transparency" in image.info or image.getexif().get(274, 1) != 1):
            raise ValueError("Expected a native RGB tile")
        pixels = np.asarray(image, dtype=np.float32)
    mean = np.asarray(norm["means"], dtype=np.float32) * 255.0
    scale = 1.0 / (np.asarray(norm["stds"], dtype=np.float32) * 255.0)
    data = (pixels - mean) * scale
    return torch.from_numpy(np.ascontiguousarray(data.transpose(2, 0, 1)))[None]


def _detect(name, expected, before, after, output_dir):
    import torch
    from PIL import Image

    root = _local(os.environ[ADAPTERS[name]])
    output = _local(output_dir)
    job = root.parent.parent / "job"
    if not output.is_relative_to(job) or output.name != "raw" or any(output.iterdir()):
        raise ValueError("Expected a fresh output folder in this job")
    model, stats = _loaded(name, expected)
    with torch.inference_mode():
        a, b = _tile(before, stats[0]), _tile(after, stats[1])
        values = model((a, b)) if name == "schanger" else model(a, b)
        if tuple(values.shape) != (1, 1, 256, 256) or not torch.isfinite(values).all():
            raise ValueError("Invalid prediction grid")
        probs = values if name == "schanger" else torch.sigmoid(values)
        if not ((probs >= 0) & (probs <= 1)).all():
            raise ValueError("Invalid probability range")
        labels = (probs[0, 0] > 0.5).to(torch.uint8).numpy()
    path = output / "mask.png"
    with path.open("xb") as file:
        Image.fromarray(labels).save(file, format="PNG")
    return {"mask_path": str(path), "changed_pixels": int(labels.sum()), "weight_sha256": expected}


def main():
    from mcp.server.fastmcp import FastMCP

    if not sys.flags.isolated:
        raise ValueError("Launch this host service with Python -I")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from agent_framework.scene_detector import _TOOLS
    from agent_framework.scene_history import _EXTERNAL

    name = sys._xoptions.get("building_expert")
    if name not in ADAPTERS:
        raise ValueError("Host-selected expert required")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    server = FastMCP(name)

    @server.tool(name=_TOOLS[name])
    def detect(image_before: str, image_after: str, output_dir: str) -> dict:
        """Detect building change in one authorized 256 by 256 RGB pair."""
        return _detect(name, _EXTERNAL[name][1], image_before, image_after, output_dir)

    server.run(transport="stdio")


if __name__ == "__main__":
    main()
