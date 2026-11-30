"""Forest-Chat Forest-Change supervised inference-only stdio service."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mcp_services.common import InferenceService, build_server, resolve_weight


def backend_factory(weight_path, device):
    from mcp_services.forest_change.backend import ForestChangeDetector
    return ForestChangeDetector(weight_path, device)


service = InferenceService(
    algorithm="ForestChat", task="forest_change", training_dataset="Forest-Change",
    weight_path=resolve_weight("forest_change", "Forest-Change_model.pth", ROOT / "RS-Weight/forest_change/Forest-Change_model.pth"),
    backend_factory=backend_factory,
    capability_overrides={
        "task_id": "T05", "independent_domain_accuracy_validated": False,
        "target_definition": "Primarily tropical/subtropical forest-cover loss in the Forest-Change label domain",
        "spatial_scope": "Source around 30 m/pixel, publisher's 480 crops resized to 256; no single-tree guarantee",
        "recovery_validation": "not established", "caption_inference": False,
        "semantic_land_cover_transition": False,
        "requires_independent_domain_validation": True,
    })
mcp = build_server(service, "rs_forestchat_mcp", "rs_forestchat_detect_forest_changes",
    "Detect binary forest-cover changes using Forest-Chat FC-Supervised Forest-Change weights. "
    "Requires aligned native RGB 256x256 PNG/JPEG files; no automatic resizing. Returns a 0/1 label mask, "
    "separate preview, pixel statistics and provenance. Source data primarily covers tropical/subtropical forest loss at medium resolution. "
    "Does not infer single-tree counts, causes, species, recovery or arbitrary land-cover transitions; no square-metre area without georeferencing.")

if __name__ == "__main__":
    mcp.run(transport="stdio")
