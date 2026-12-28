"""Read-only observations inside the existing CPU detector processes.

Run as a private stdio adapter. No additional MCP tools, input fields or weights
are exposed to the planner. A failed observation must not fail a detector pass.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from mcp_services.cross_scene.forest_review import FOREST_WEIGHT, SEMANTIC_WEIGHT


def digest(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _forest_grade(logits, images, support_path):
    from mcp_services.cross_scene.forest_review.support import forest_grade, forest_signals

    scores = logits.detach().cpu().numpy()
    if scores.shape != (1, 2, 256, 256) or scores.dtype != np.float32 or not np.isfinite(scores).all():
        raise ValueError("Invalid forest observations")
    frames = []
    for path in images:
        with Image.open(path) as image:
            frames.append(np.array(image))
    return forest_grade(forest_signals(scores[0, 1] - scores[0, 0], frames, support_path))


def _scores(raw):
    import torch

    binary, early, late = raw
    if (tuple(binary.shape) != (1, 2, 512, 512)
            or any(tuple(x.shape) != (1, 7, 512, 512) for x in (early, late))
            or not all(torch.isfinite(x).all().item() for x in raw)):
        raise ValueError("Unexpected semantic heads")
    # Original SECOND class 3. Exclude the unassigned channel only for this
    # descriptive tree score. Neither the logits nor the prediction are changed.
    trees = [head[0, 1:].softmax(dim=0)[2] for head in (early, late)]
    background = [head[0].softmax(dim=0)[0] for head in (early, late)]
    return torch.stack([binary[0, 1] - binary[0, 0], *trees, *background]).detach().cpu().numpy().astype("<f2")


def validate(maps, scores):
    if (maps.shape != (3, 512, 512) or maps.dtype != np.uint8 or maps[0].max() > 1
            or maps.max() > 6 or np.any(maps[1:, maps[0] == 0])):
        raise ValueError("Invalid semantic labels")
    if (scores.shape != (5, 512, 512) or scores.dtype != np.dtype("<f2")
            or not np.isfinite(scores).all() or np.min(scores[1:]) < 0 or np.max(scores[1:]) > 1):
        raise ValueError("Invalid semantic evidence")
    if np.any((maps[0] == 0) & (scores[0] > 0)) or np.any((maps[0] == 1) & (scores[0] < 0)):
        raise ValueError("Semantic evidence disagrees with the mask")


class Observer:
    def __init__(self, backend, folder, support_path):
        self.native = backend
        self.folder = folder
        self.support_path = support_path

    def __getattr__(self, key):
        return getattr(self.native, key)

    def detect(self, before, after):
        from mcp_services.common import sha256 as file_digest

        images = (before, after)
        captured = []
        weight = self.native.weight_sha256
        if str(self.native.device) != "cpu" or weight not in (FOREST_WEIGHT, SEMANTIC_WEIGHT):
            return self.native.detect(*images)

        def observe(_module, _inputs, raw):
            try:
                if weight == FOREST_WEIGHT:
                    captured.append(_forest_grade(raw, images, self.support_path))
                else:
                    captured.append(_scores(raw))
            except Exception:
                captured.append(None)
            # PyTorch forward hooks must return None to preserve the output.

        try:
            pins = [file_digest(x) for x in images]
            hook = self.native.model.register_forward_hook(observe)
        except Exception:
            return self.native.detect(*images)
        try:
            prediction = self.native.detect(*images)
        finally:
            hook.remove()

        try:
            if len(captured) != 1 or captured[0] is None or pins != [file_digest(x) for x in images]:
                return prediction
            info = dict(inputs=pins, weight=weight)
            if weight == FOREST_WEIGHT:
                info.update(maps=digest(prediction), grade=captured[0])
            else:
                maps = np.stack([prediction[k] for k in ("mask", "semantic_before", "semantic_after")])
                validate(maps, captured[0])
                info.update(maps=digest(maps), scores=digest(captured[0]))
                with (self.folder / "scores.f16").open("xb") as out:
                    out.write(captured[0].tobytes())
            with (self.folder / "observation.json").open("x", encoding="utf-8") as out:
                json.dump(info, out, allow_nan=False)
        except Exception:
            # Missing/invalid sidecars are reported by the host as unavailable.
            pass
        return prediction


def serve(service_name, directory, support):
    if service_name == "forest_change":
        from mcp_services.forest_change.server import service, mcp, backend_factory
    elif service_name == "mambascd_second":
        from mcp_services.mambascd_second.server import service, mcp, backend_factory
    else:
        raise ValueError("Unexpected detector")
    folder = Path(directory)
    if not folder.is_absolute() or folder.resolve(strict=True) != folder or not folder.is_dir():
        raise ValueError("Invalid private review directory")

    def factory(weight_path, device):
        return Observer(backend_factory(weight_path, device), folder, Path(support))

    service.backend_factory = factory
    mcp.run(transport="stdio")


if __name__ == "__main__":
    serve(*sys.argv[1:])
