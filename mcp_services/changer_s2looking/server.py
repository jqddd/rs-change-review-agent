"""Side-looking building checkpoint with explicit native 1024 input contract."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mcp_services.common import InferenceService, build_server, resolve_weight


def backend_factory(weight_path, device):
    from mcp_services.changer_s2looking.backend import BuildingDetector
    return BuildingDetector(weight_path, device)


service = InferenceService(
    algorithm="Changer_S2Looking", task="building_change", training_dataset="S2Looking",
    input_size=(1024, 1024),
    weight_path=resolve_weight("changer_s2looking", "changer_r18_s2looking_state_dict.pt", ROOT / "RS-Weight/changer_s2looking/changer_r18_s2looking_state_dict.pt"),
    backend_factory=backend_factory,
    capability_overrides={
        "trained_on": "S2Looking", "target_object": "building", "output_encoding": "binary",
        "method_family": "cnn", "checkpoint_id": "changer-r18-s2looking-official-20220726",
        "domain_notes": "Side-looking rural building-change task candidate; no claim of best accuracy for arbitrary side-looking images",
        "test_protocol": "native1024 whole-image; author training crop512; no automatic resizing/TTA",
        "cross_dataset_accuracy_verified": False,
        "warnings": ["Inference port; protocol/numerical checks are not S2Looking test accuracy reproduction."]})
mcp = build_server(service, "rs_changer_s2looking_mcp", "rs_changer_s2looking_detect_buildings",
    "Detect binary building changes using ChangerEx-R18 S2Looking task weights, a candidate for side-looking rural optical imagery. "
    "Requires native aligned RGB PNG/JPEG exactly 1024x1024, matching the author's whole-image test scale; no resizing. "
    "Rejects 256/512 inputs instead of silently enlarging them. Returns 0/1 mask, red preview, pixel statistics and weight provenance. "
    "No roads, construction/demolition direction, registration correction or calibrated confidence. Side-looking domain suitability is not independently verified.")

if __name__ == "__main__":
    mcp.run(transport="stdio")
