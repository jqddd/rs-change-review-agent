"""Run fixed, published SChanger-small checkpoints through a local MCP service."""
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from typing import Annotated
from uuid import uuid4

from mcp.server.fastmcp import FastMCP
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mcp_services.building_tile import read_rgb_tile
from mcp_services.levir_overlap import run_overlap
from mcp_services.position_probe import MAX_PROBE_PAIRS, ProbePair, ProbeResult, run_probe


CHECKPOINTS = {
    "s2looking": ("s2looking", "70fe41a9c0c58ac447cd69dfd863c48ae5902186bffc39ab96f99093057b184c"),
    "levir-cd+": ("levir_plus", "5a8e7bfa3222354d12a55e1f205c86f2e4199384be7e7b91aefbc07ca8408530"),
}
mcp = FastMCP("schanger")


class Detection(BaseModel):
    mask_path: str
    changed_pixels: int = Field(ge=0, le=65536)


@lru_cache(maxsize=2)
def load_backend(dataset):
    # Only the operator's local service configuration supplies this path.
    root = Path(os.environ["SCHANGER_HOME"]).resolve(strict=True)
    checkout = root / "upstream"
    suffix, expected = CHECKPOINTS[dataset]
    weights = root / f"schanger_small_{suffix}.pth"
    if sha256(weights.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Expected the official SChanger-small {dataset} checkpoint")
    if str(checkout) not in sys.path:
        sys.path.insert(0, str(checkout))
    from cd.SChanger import schanger_small
    from evaluation.evaluate import validate_normalization

    stats_file = checkout / f"evaluation/normalization/{suffix}.json"
    stats = validate_normalization(json.loads(stats_file.read_text(encoding="utf-8")))
    torch.set_num_threads(2)
    model = schanger_small(dataset, pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["state_dict"], strict=True)
    return model.eval(), stats


def read_tile(path: str, stats: dict):
    pixels = read_rgb_tile(path)
    # Same training statistics and arithmetic as upstream evaluation.PairedTiles.
    means = np.asarray(stats["means"], dtype=np.float32) * 255.0
    scales = 1.0 / (np.asarray(stats["stds"], dtype=np.float32) * 255.0)
    normalized = (pixels - means) * scales
    return torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1))).unsqueeze(0)


def predict_mask(image_before: str, image_after: str, dataset: str, path: Path) -> int:
    model, stats = load_backend(dataset)
    first, second = read_tile(image_before, stats["A"]), read_tile(image_after, stats["B"])
    with torch.inference_mode():
        probabilities = model((first, second))
    if (probabilities.shape != (1, 1, 256, 256) or not torch.isfinite(probabilities).all()
            or probabilities.min() < 0 or probabilities.max() > 1):
        raise ValueError("SChanger returned an invalid probability map")
    mask = (probabilities[0, 0] > 0.5).numpy().astype(np.uint8)
    Image.fromarray(mask).save(path)
    return int(mask.sum())


def detect(image_before: str, image_after: str, dataset: str) -> Detection:
    output = Path(os.environ["SCHANGER_OUTPUT"]).resolve() / uuid4().hex
    output.mkdir(parents=True)
    path = output / "mask_label.png"
    return Detection(mask_path=str(path), changed_pixels=predict_mask(image_before, image_after, dataset, path))


@mcp.tool()
def schanger_detect_building_change(image_before: str, image_after: str) -> Detection:
    """Run fixed S2Looking weights on two aligned chronological RGB tiles. Returns a 0/1 mask."""
    return detect(image_before, image_after, "s2looking")


@mcp.tool()
def schanger_levirplus_detect_building_change(image_before: str, image_after: str) -> Detection:
    """Run fixed LEVIR-CD+ weights on two aligned chronological RGB tiles. Returns a 0/1 mask."""
    return detect(image_before, image_after, "levir-cd+")


def position_probe(pairs, output_dir, dataset):
    def predict(before, after, path):
        predict_mask(before, after, dataset, path)

    return run_probe(pairs, output_dir, predict, CHECKPOINTS[dataset][1])


@mcp.tool()
def schanger_position_probe(pairs: Annotated[list[ProbePair], Field(min_length=10, max_length=MAX_PROBE_PAIRS)],
                            output_dir: str) -> ProbeResult:
    """Run the fixed S2Looking checkpoint across prepared 256x256 RGB probe pairs."""
    return position_probe(pairs, output_dir, "s2looking")


@mcp.tool()
def schanger_levirplus_position_probe(pairs: Annotated[list[ProbePair], Field(min_length=10, max_length=MAX_PROBE_PAIRS)],
                                      output_dir: str) -> ProbeResult:
    """Run the fixed LEVIR-CD+ checkpoint across prepared 256x256 RGB probe pairs."""
    return position_probe(pairs, output_dir, "levir-cd+")


@mcp.tool()
def schanger_levirplus_review_overlap(image_before: str, image_after: str, source: dict,
                                      initial_mask: str, initial_sha256: str) -> dict:
    """Run the fixed LEVIR-CD+ checkpoint on overlapping windows bound to a native-grid receipt."""
    pair = dict(before=image_before, after=image_after)
    output = Path(os.environ["SCHANGER_OUTPUT"]).resolve() / uuid4().hex

    def predict(before, after, path):
        predict_mask(before, after, "levir-cd+", path)

    try:
        return run_overlap(pair, source, initial_mask, initial_sha256, output, predict)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        return dict(status="not_applied", reason=str(exc))


if __name__ == "__main__":
    mcp.run(transport="stdio")
