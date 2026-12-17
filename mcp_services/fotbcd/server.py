"""Local FOTBCD HybridSiam-CD inference through MCP stdio."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import sys
from typing import Annotated
from uuid import uuid4

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mcp_services.position_probe import MAX_PROBE_PAIRS, ProbePair, ProbeResult, run_probe

server = FastMCP("fotbcd-hybridsiam")
SHA256 = "01fde316902691e7c97dfb468570611870f916de6e1e70aaf671caea10610eed"


@lru_cache(maxsize=1)
def load_model():
    import torch

    source = Path(os.environ["FOTBCD_SOURCE"]).resolve(strict=True)
    weights = Path(os.environ["FOTBCD_WEIGHTS"]).resolve(strict=True)
    with weights.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise ValueError("Expected the official FOTBCD binary checkpoint")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from config import CFG
    from model import build_model

    torch.set_num_threads(4)
    CFG.PRETRAINED = False
    model = build_model(CFG)
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state.get("model", state), strict=True, assign=True)
    return model.eval()


def tensor(path):
    import torch
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    from mcp_services.building_tile import read_rgb_tile
    x = torch.from_numpy(read_rgb_tile(path) / 255.).permute(2, 0, 1)
    return ((x - torch.tensor([.485, .456, .406])[:, None, None]) /
            torch.tensor([.229, .224, .225])[:, None, None]).unsqueeze(0)


def predict(a, b):
    import torch
    with torch.inference_mode():
        return load_model().predict(a, b)[0, 0].byte().numpy()


def save_mask(mask, path):
    from PIL import Image
    Image.fromarray(mask).save(path)
    return str(path)


def output_directory():
    directory = Path(os.environ["FOTBCD_OUTPUT"]).resolve() / uuid4().hex
    directory.mkdir(parents=True)
    return directory


def predict_mask(image_before, image_after, output):
    labels = predict(tensor(image_before), tensor(image_after))
    save_mask(labels, output)
    return int(labels.sum())


@server.tool()
def fotbcd_detect_building_change(image_before: str, image_after: str) -> dict:
    """Predict binary building change on aligned, fully valid 256x256 RGB tiles. Foreground is 1."""
    path = output_directory() / "mask_label.png"
    return {"mask_path": str(path), "changed_pixels": predict_mask(image_before, image_after, path)}


@server.tool()
def fotbcd_position_probe(pairs: Annotated[list[ProbePair], Field(min_length=10, max_length=MAX_PROBE_PAIRS)],
                          output_dir: str) -> ProbeResult:
    """Run the fixed FOTBCD checkpoint across prepared 256x256 RGB probe pairs."""
    return run_probe(pairs, output_dir, predict_mask, SHA256)


class ViewsReview(BaseModel):
    mask_path: str
    initial_mask: str
    modified_pixels: int
    added_pixels: int
    removed_pixels: int
    disagreement_mask: str
    disagreement_pixels: int
    views: list[dict[str, str]]


@server.tool()
def fotbcd_review_views(image_before: str, image_after: str, initial_mask: str) -> ViewsReview:
    """Review the original FOTBCD mask with the same checkpoint in four orientations.

    Returns a candidate on the original grid. A tied vote keeps the initial pixel.
    The disagreement layer marks differences between views, including ties.
    """
    import numpy as np
    from PIL import Image

    if not Path(initial_mask).is_absolute():
        raise ValueError("Expected an absolute path to the initial mask")
    with Image.open(initial_mask) as image:
        mask = np.array(image)
    if mask.shape != (256, 256) or not np.isin(mask, [0, 1]).all():
        raise ValueError("Expected a 256x256 binary label mask encoded as 0/1")
    a, b = tensor(image_before), tensor(image_after)
    directory = output_directory()
    total = np.zeros_like(mask, dtype=np.uint8)
    views = []
    for name, axes in (("original", ()), ("horizontal", (-1,)), ("vertical", (-2,)), ("both", (-2, -1))):
        labels = predict(a.flip(axes), b.flip(axes))
        if not axes and not np.array_equal(labels, mask):
            raise ValueError("The original view did not reproduce the supplied fixed-model mask")
        restored = np.flip(labels, axis=axes)
        total += restored
        path = save_mask(restored, directory / (name + ".png"))
        views.append({"view": name, "mask_path": path, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()})
    candidate = ((total > 2) | ((total == 2) & (mask == 1))).astype(np.uint8)
    disagreement = ((total > 0) & (total < 4)).astype(np.uint8)
    return ViewsReview(mask_path=save_mask(candidate, directory / "candidate.png"), initial_mask=initial_mask,
                       modified_pixels=int((mask != candidate).sum()), added_pixels=int((candidate > mask).sum()),
                       removed_pixels=int((candidate < mask).sum()), views=views,
                       disagreement_mask=save_mask(disagreement, directory / "disagreement.png"),
                       disagreement_pixels=int(disagreement.sum()))


if __name__ == "__main__":
    server.run(transport="stdio")
