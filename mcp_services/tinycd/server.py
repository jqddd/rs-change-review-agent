"""TinyCD stdio entry point; launch only through this project's uv environment."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mcp_services.common import InferenceService, build_server, resolve_weight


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

if __name__ == "__main__":
    mcp.run(transport="stdio")
