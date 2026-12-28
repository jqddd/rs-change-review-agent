"""Private, input-bound observations. No paths or image data go to the planner."""
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

from agent_framework.adaptive import sha, verify
from agent_framework.mcp_bridge import server_parameters
from . import FOREST_TOOL, FOREST_WEIGHT, SEMANTIC_TOOL, SEMANTIC_WEIGHT, SUPPORT_WEIGHT
from . import observer
from .rules import region

ROLES = ("before", "after")


def enough_memory():
    """The auxiliary detector is optional. Prefer the primary when under pressure."""
    if sys.platform != "darwin":
        return True  # On other platforms the host owns process and memory limits.
    try:
        reply = subprocess.run(["/usr/bin/memory_pressure", "-Q"], capture_output=True,
                               check=True, text=True, timeout=4)
        return int(reply.stdout.rsplit(":", 1)[1].strip().rstrip("%")) >= 30
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return False


def write_json(path, value):
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, ensure_ascii=False, allow_nan=False, indent=2)


def read_rgb(path):
    if path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("Oversized input")
    with Image.open(path) as image:
        if (image.size not in ((256, 256), (512, 512)) or image.mode != "RGB"
                or image.format not in ("PNG", "JPEG") or getattr(image, "n_frames", 1) != 1
                or image.getexif().get(274, 1) != 1 or "transparency" in image.info
                or any("nodata" in k.lower() for k in image.info) or image.info.get("fully_valid") == "false"):
            raise ValueError("Native, valid, aligned RGB pair required")
        return np.array(image)


@dataclass
class Pair:
    paths: tuple
    images: tuple
    pins: tuple

    @classmethod
    def load(cls, paths, expected):
        images = tuple(read_rgb(path) for path in paths)
        if len(images) != 2 or images[0].shape != images[1].shape or np.array_equal(*images):
            raise ValueError("Two distinct, same-size images required")
        pair = cls(tuple(paths), images, tuple(expected))
        pair.check()
        return pair

    def check(self):
        if tuple(sha(p) for p in self.paths) != self.pins:
            raise ValueError("Input changed")

    @property
    def width(self):
        return self.images[0].shape[1]

    def tile(self, folder, index):
        # PNG round trip retains native pixels, including for decoded JPEG sources.
        paths = tuple(folder / f"window-{index}-{role}.png" for role in ROLES)
        frames = tuple(im[region(index)] for im in self.images)
        for pixels, path in zip(frames, paths, strict=True):
            Image.fromarray(pixels).save(path)
        tile = Pair.load(paths, [sha(path) for path in paths])
        if not all(np.array_equal(x, y) for x, y in zip(tile.images, frames, strict=True)):
            raise ValueError("Window mismatch")
        return tile

    def position(self, full):
        if (full is None or self.width != 256 or full.width != 512
                or any(not np.any(im != im[0, 0]) for im in (*self.images, *full.images))):
            return None
        hits = [i for i in range(4) if all(np.array_equal(x, y[region(i)])
                                           for x, y in zip(self.images, full.images, strict=True))]
        return hits[0] if len(hits) == 1 else None


def load_context(folder, context):
    """Copy only explicitly bound parent frames. Never search neighbouring files."""
    if not context:
        return None
    paths, pins = [], []
    for role in ROLES:
        entry = context[role]
        source = Path(entry["path"])
        if not source.is_absolute() or not source.is_file():
            raise ValueError("Invalid parent image")
        with source.open("rb") as stream:
            data = stream.read(8 * 1024 * 1024 + 1)
        dest = folder / ("context-" + role + source.suffix)
        with dest.open("xb") as stream:
            stream.write(data)
        paths.append(dest)
        pins.append(entry["sha256"])
    return Pair.load(paths, pins)


def support_file(selector):
    """Optional deployment asset, independent of the two large public model weights."""
    try:
        root = Path(selector["env"]["RS_CHECKPOINT_ROOT"])
        path = root / "RS-Weight" / "forest_change" / "forest_support_v1.npz"
        if (root.is_absolute() and path.is_file() and path.resolve().is_relative_to(root.resolve())
                and path.stat().st_size == 269026 and sha(path) == SUPPORT_WEIGHT):
            return path
    except (KeyError, OSError, TypeError, ValueError):
        pass
    return None


def observed(name, spec, folder, support=None):
    """Adapt only a trusted stock stdio launcher, using its existing venv or uv."""
    params = server_parameters(name, spec, "cpu")
    args = list(params.args)
    expected = ("mcp_services", name, "server.py")
    if (not args or Path(args[-1]).parts[-3:] != expected
            or name not in ("forest_change", "mambascd_second")):
        raise ValueError("Stock detector entrypoint required")
    entry = Path(args[-1])
    if not entry.is_absolute():
        entry = Path(params.cwd) / entry
    if sha(entry) != sha(Path(__file__).resolve().parents[2] / name / "server.py"):
        raise ValueError("Unsupported deployment entrypoint")
    args[-1:] = [str(Path(observer.__file__).resolve()), name, str(folder), str(support or "")]
    return dict(spec, command=params.command, args=args, cwd=str(params.cwd),
                env=params.env or {}, result_contract="rs_inference")


def _label(path, side):
    with Image.open(path) as image:
        if image.size != (side, side) or image.mode != "L" or image.format != "PNG":
            raise ValueError("Unexpected label encoding")
        return np.array(image)


def checked_maps(bridge, pair, trace, *, semantic=False):
    """Bind the last detector pass back to its model, inputs, files and pixel counts."""
    task, domain, tool, weight = (
        ("T04", "semantic_land_cover_change", SEMANTIC_TOOL, SEMANTIC_WEIGHT)
        if semantic else ("T05", "forest_change", FOREST_TOOL, FOREST_WEIGHT)
    )
    pair.check()
    call = bridge.invocations[-1]
    result = call["result"]
    provenance = result["provenance"]
    if (not call["ok"] or call["tool"] != tool or trace["intent"]["task"] != task
            or len(trace["deliveries"]) != 1 or trace["deliveries"][0]["tool"] != tool
            or provenance["task"] != domain or provenance["weight_sha256"] != weight
            or (semantic and provenance["device"] != "cpu")):
        raise ValueError("Unexpected detector")
    for role, path in zip(ROLES, pair.paths, strict=True):
        key = "image_" + role
        if call["arguments"][key] != str(path) or provenance["inputs"][key] != str(path):
            raise ValueError("Detector input mismatch")
    files = verify(call, trace["intent"], tool)
    if (files != trace["deliveries"][0]["artifacts"]
            or any(not Path(p).resolve().is_relative_to(bridge.run_dir / "artifacts") for p in files.values())
            or json.loads(Path(files["run_record"]).read_bytes()) != result):
        raise ValueError("Detector evidence changed")
    mask = _label(files["mask_label"], pair.width)
    diag = result["diagnostics"]
    if (mask.max() > 1 or int(mask.sum()) != diag["changed_pixels"]
            or mask.size != diag["total_pixels"]):
        raise ValueError("Invalid mask counts")
    if not semantic:
        return mask
    a, b = (_label(files[k], 512) for k in ("semantic_before", "semantic_after"))
    codes = np.where((mask > 0) & (a > 0) & (b > 0), a.astype(np.uint16)*256 + b, 0)
    with Image.open(files["transition_label"]) as image:
        if image.size != (512, 512) or not np.array_equal(np.asarray(image), codes):
            raise ValueError("Invalid transitions")
    return np.stack((mask, a, b))


def read_observation(path, pair, maps, *, semantic=False):
    meta = json.loads((path / "observation.json").read_bytes())
    if (meta["inputs"] != list(pair.pins) or meta["maps"] != observer.digest(maps)
            or meta["weight"] != (SEMANTIC_WEIGHT if semantic else FOREST_WEIGHT)):
        raise ValueError("Unbound observations")
    if not semantic:
        grade = meta["grade"]
        if type(grade) is not int or grade not in range(-1, 4):
            raise ValueError("Invalid grade")
        return grade
    raw = path / "scores.f16"
    if raw.stat().st_size != 5 * 512 * 512 * 2:
        raise ValueError("Invalid auxiliary evidence size")
    scores = np.fromfile(raw, dtype="<f2").reshape(5, 512, 512)
    if meta["scores"] != observer.digest(scores):
        raise ValueError("Invalid auxiliary digest")
    observer.validate(maps, scores)
    return scores
