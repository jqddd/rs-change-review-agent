"""TinyCD stdio entry point; launch only through this project's uv environment."""
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
from mcp.types import ToolAnnotations
from algorithms.pair_grid.handoff import infer as infer_tiles
from mcp_services.common import (InferenceResult, InferenceService, absolute_path, build_server,
                                 operation_directory, operation_result, resolve_weight, sha256, validate_image)


def backend_factory(weight_path, device):
    from mcp_services.tinycd.backend import BuildingDetector
    return BuildingDetector(weight_path, device)


service = InferenceService(
    algorithm="TinyCD", task="building_change",
    weight_path=resolve_weight("tinycd", "levir_best.pth", ROOT / "algorithms/tinycd/pretrained_models/levir_best.pth"),
    backend_factory=backend_factory)
mcp = build_server(service, "rs_tinycd_mcp", "rs_tinycd_detect_buildings",
    "Detect binary building changes between two aligned RGB optical images using TinyCD (LEVIR-CD weights). "
    "Requires native 256x256 PNG/JPEG; no resizing. Returns a 0/1 label mask, separate colour preview, pixel statistics and provenance. "
    "Creates new local output files. Does not classify roads, vegetation, construction/demolition direction, or validate result quality.")

ANNOTATIONS = ToolAnnotations(readOnlyHint=False, destructiveHint=False,
                              idempotentHint=False, openWorldHint=False)


def get_backend():
    if service.backend is None:
        service.backend = backend_factory(service.weight_path, os.environ.get("RS_DEVICE", "auto"))
    return service.backend


@mcp.tool(name="rs_tinycd_detect_tiles", annotations=ANNOTATIONS)
def tiles(tile_manifest: str, output_dir: str) -> InferenceResult:
    """Detect all full-valid RGB256 tiles from rs_prepare_pair_tiles with TinyCD (LEVIR-CD). Preserve batch IDs and skip padding/partial coverage."""
    started = perf_counter()
    source = absolute_path(tile_manifest, "tile_manifest")
    directory = operation_directory(output_dir, "tinycd_tiles")
    target = directory / "predictions"
    with service.lock, redirect_stdout(sys.stderr):
        infer_tiles(source, target, lambda a, b: get_backend().detect(a, b))
    manifest = target / "coverage.json"
    coverage = json.loads(manifest.read_text(encoding="utf-8"))
    detected = sum(row["status"] == "detected" for row in coverage["tiles"])
    return operation_result(directory, "TinyCD tile predictions",
                            {"batch": coverage["batch"], "detected_tiles": detected,
                             "skipped_tiles": len(coverage["tiles"]) - detected},
                            started, artifacts=[{"kind": "prediction_manifest", "path": str(manifest)}],
                            provenance={"weight_sha256": sha256(service.weight_path) if detected else None,
                                        "input_manifest_sha256": sha256(source)})


@mcp.tool(name="rs_tinycd_measure_flip_stability", annotations=ANNOTATIONS)
def flip(image_before: str, image_after: str, output_dir: str) -> InferenceResult:
    """Return TinyCD raw sigmoid scores, initial mask and a mask predicted after flipping both images and mapping back."""
    started = perf_counter()
    before = validate_image(image_before, "image_before")
    after = validate_image(image_after, "image_after")
    with service.lock, redirect_stdout(sys.stderr):
        probability, flipped = get_backend().stability_evidence(before, after)
    directory = operation_directory(output_dir, "tinycd_flip")
    score_path = directory / "probability.npy"
    np.save(score_path, probability)
    mask, peer = probability > .5, flipped > .5
    paths = [(directory / "mask_label.png", mask), (directory / "flipped_peer.png", peer)]
    for path, values in paths:
        Image.fromarray(values.astype(np.uint8)).save(path)
    return operation_result(directory, "TinyCD flip stability candidates",
                            {"disagreement_pixels": int((mask != peer).sum()), "threshold": .5,
                             "score_calibrated": False}, started,
                            artifacts=[{"kind": kind, "path": str(path)} for kind, path in
                                       (("probability", score_path), ("mask_label", paths[0][0]), ("peer_mask", paths[1][0]))],
                            provenance={"weight_sha256": sha256(service.weight_path)})


@mcp.resource("rs://capabilities/tinycd_evidence")
def extra_capabilities() -> str:
    return json.dumps({"tool_names": ["rs_tinycd_detect_tiles", "rs_tinycd_measure_flip_stability"],
                       "training_dataset": "LEVIR-CD", "input_size": [256, 256],
                       "available_for_inference": service.weight_path.is_file()})


if __name__ == "__main__":
    mcp.run(transport="stdio")
