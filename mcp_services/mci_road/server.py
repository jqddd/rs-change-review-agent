"""MCI road-change stdio entry point, in a separate uv environment."""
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
from mcp_services.common import (InferenceResult, InferenceService, build_server, operation_directory,
                                 operation_result, resolve_weight, sha256, validate_image)


def backend_factory(weight_path, device):
    from mcp_services.mci_road.backend import RoadDetector
    return RoadDetector(weight_path, device)


service = InferenceService(
    algorithm="MCI", task="road_change",
    weight_path=resolve_weight("mci", "MCI_model.pth", ROOT / "Multi_change/models_ckpt/MCI_model.pth"),
    backend_factory=backend_factory)
mcp = build_server(service, "rs_mci_road_mcp", "rs_mci_detect_roads",
    "Detect binary road changes between two aligned RGB optical images using MCI (LEVIR-MCI weights). "
    "Requires native 256x256 PNG/JPEG; no resizing. Uses the original three-class argmax then selects road class 1, "
    "returning a 0/1 label mask, separate preview, pixel statistics and provenance. Creates new files. "
    "No captioning, road topology, change direction or road-quality guarantee.")

ANNOTATIONS = ToolAnnotations(readOnlyHint=False, destructiveHint=False,
                              idempotentHint=False, openWorldHint=False)
CLASSES = {"0": "background", "1": "road_change", "2": "building_change"}


def inference(before, after, operation):
    a, b = (validate_image(path, field) for path, field in ((before, "image_before"), (after, "image_after")))
    with service.lock, redirect_stdout(sys.stderr):
        if service.backend is None:
            service.backend = backend_factory(service.weight_path, os.environ.get("RS_DEVICE", "auto"))
        backend = service.backend
        result = operation(backend, a, b)
        provenance = {"algorithm": "MCI", "training_dataset": "LEVIR-MCI", "device": str(backend.device),
                      "inputs": {"image_before": str(a), "image_after": str(b)},
                      "input_sha256": {"image_before": sha256(a), "image_after": sha256(b)},
                      "weight_sha256": sha256(service.weight_path)}
        return result, provenance


@mcp.tool(name="rs_mci_describe_changes", annotations=ANNOTATIONS)
def describe(image_before: str, image_after: str, output_dir: str) -> InferenceResult:
    """Generate an English whole-pair MCI caption from two aligned RGB256 PNG/JPEG images."""
    started = perf_counter()
    caption, provenance = inference(image_before, image_after, lambda backend, a, b: backend.describe(a, b))
    directory = operation_directory(output_dir, "mci_caption")
    return operation_result(directory, "MCI change caption", {"caption": caption, "language": "en"},
                            started, provenance=provenance, warnings=["Description is a model prediction."])


@mcp.tool(name="rs_mci_detect_semantic_changes", annotations=ANNOTATIONS)
def detect_semantic(image_before: str, image_after: str, output_dir: str) -> InferenceResult:
    """Return the original MCI three-class mask (0 background, 1 road, 2 building) from aligned RGB256 PNG/JPEG."""
    started = perf_counter()

    def predict(backend, a, b):
        values = backend.predict_logits(a, b).detach().cpu().numpy()
        if values.shape != (1, 3, 256, 256) or not np.isfinite(values).all():
            raise ValueError("Expected finite MCI logits of shape 1x3x256x256")
        return values[0].argmax(axis=0).astype(np.uint8)

    mask, provenance = inference(image_before, image_after, predict)
    directory = operation_directory(output_dir, "mci_landcover")
    path = directory / "mask_label.png"
    Image.fromarray(mask).save(path)
    counts = np.bincount(mask.ravel(), minlength=3)
    return operation_result(directory, "MCI three-class change mask",
                            {"class_pixels": dict(zip(CLASSES, counts.tolist())), "labels": CLASSES},
                            started, provenance=provenance,
                            artifacts=[{"kind": "mask_label", "path": str(path), "labels": CLASSES}])


@mcp.tool(name="rs_mci_detect_buildings", annotations=ANNOTATIONS)
def detect_buildings(image_before: str, image_after: str, output_dir: str) -> InferenceResult:
    """Detect binary building change using MCI three-class argmax then class 2. Requires aligned RGB256 PNG/JPEG. Output 0 other, 1 building change."""
    started = perf_counter()

    def predict(backend, a, b):
        values = backend.predict_logits(a, b).detach().cpu().numpy()
        if values.shape != (1, 3, 256, 256) or not np.isfinite(values).all():
            raise ValueError("Expected finite MCI logits of shape 1x3x256x256")
        return (values[0].argmax(axis=0) == 2).astype(np.uint8)

    mask, provenance = inference(image_before, image_after, predict)
    directory = operation_directory(output_dir, "mci_building")
    path = directory / "mask_label.png"
    Image.fromarray(mask).save(path)
    labels = {"0": "unchanged_or_other", "1": "building_change"}
    return operation_result(directory, "MCI building change mask",
                            {"changed_pixels": int(mask.sum()), "total_pixels": int(mask.size), "labels": labels},
                            started, provenance=provenance,
                            artifacts=[{"kind": "mask_label", "path": str(path), "labels": labels}])


@mcp.resource("rs://capabilities/mci_multitask")
def mci_capabilities() -> str:
    return json.dumps({"tool_names": ["rs_mci_describe_changes", "rs_mci_detect_semantic_changes", "rs_mci_detect_buildings"],
                       "input_size": [256, 256], "training_dataset": "LEVIR-MCI",
                       "alignment_required": True, "available_for_inference": service.weight_path.is_file()})


if __name__ == "__main__":
    mcp.run(transport="stdio")
