"""MCI road-change stdio entry point, in a separate uv environment."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mcp_services.common import InferenceService, build_server, resolve_weight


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

if __name__ == "__main__":
    mcp.run(transport="stdio")
