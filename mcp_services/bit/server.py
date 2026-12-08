"""BIT with the pre-existing LEVIR building checkpoint."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mcp_services.common import InferenceService, build_server, resolve_weight
from mcp_services.legacy_backend import DetectorAdapter, select_device, verify_weight


def load(weight, device):
    from algorithms.bit.inference import BIT

    verify_weight(weight, "c159ba76143447f58c9f367ce8126a0014f2e4ba218cdb97cca173952c38cb3b")
    return DetectorAdapter(BIT(weight, select_device(device)), upstream="justchenhao/BIT_CD",
                           architecture="base_transformer_pos_s4_dd8_dedim8",
                           preprocessing="native RGB256; ToTensor and normalize to [-1,1]")


service = InferenceService(algorithm="BIT", task="building_change", training_dataset="LEVIR-CD",
                           weight_path=resolve_weight("bit", "best_ckpt.pt",
                                                      ROOT / "algorithms/bit/checkpoints/best_ckpt.pt"),
                           backend_factory=load)
mcp = build_server(service, "rs_bit_mcp", "rs_bit_detect_buildings",
                   "Detect building changes with the LEVIR-CD BIT checkpoint on aligned RGB256 PNG/JPEG. "
                   "Returns a binary building-change candidate mask.")

if __name__ == "__main__":
    mcp.run(transport="stdio")
