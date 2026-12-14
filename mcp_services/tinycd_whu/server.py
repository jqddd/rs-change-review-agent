"""WHU-specific TinyCD checkpoint, isolated from the existing LEVIR tool."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mcp_services.common import InferenceService, build_server, resolve_weight, sha256

EXPECTED_SHA256 = "13759cd8ccaa1397ad086a848f6d306ccc51df1ae468aecdfc2a7722fc5a8fb4"


def backend_factory(weight_path, device):
    if sha256(Path(weight_path)) != EXPECTED_SHA256:
        raise ValueError("Expected the pinned official whu_best.pth; LEVIR weights cannot substitute for WHU weights")
    from mcp_services.tinycd.backend import BuildingDetector
    from algorithms.tinycd_whu.inference import TinyCDWHU
    return BuildingDetector(weight_path, device, training_dataset="WHU-CD", checkpoint_name="whu_best.pth", model_factory=TinyCDWHU)


service = InferenceService(
    algorithm="TinyCD_WHU", task="building_change", training_dataset="WHU-CD",
    weight_path=resolve_weight("tinycd_whu", "whu_best.pth", ROOT / "RS-Weight/tinycd_whu/whu_best.pth"),
    backend_factory=backend_factory,
    capability_overrides={
        "trained_on": "WHU-CD", "target_object": "building", "output_encoding": "binary",
        "method_family": "cnn", "checkpoint_id": "tinycd-whu-official",
        "domain_notes": "WHU-CD aerial building-change checkpoint; task/domain candidate, not verified best on arbitrary aerial images",
        "cross_dataset_accuracy_verified": False,
        "warnings": ["WHU training does not guarantee generalization; no independent target-domain accuracy validation is claimed.",
                     "Public WHU checkpoint needs a three-key namespace migration; all tensors load strictly, but the exact original training graph has not been independently recovered."]})
mcp = build_server(service, "rs_tinycd_whu_mcp", "rs_tinycd_whu_detect_buildings",
    "Detect binary building changes with the official TinyCD WHU-CD checkpoint (aerial building-change candidate). "
    "Distinct from TinyCD LEVIR weights. Requires native aligned RGB PNG/JPEG 256x256; no resizing. "
    "Returns 0/1 mask, red preview, pixel statistics and exact weight provenance. "
    "No road classes, construction/demolition direction, alignment check, calibrated confidence or guarantee of best domain accuracy.")

if __name__ == "__main__":
    mcp.run(transport="stdio")
