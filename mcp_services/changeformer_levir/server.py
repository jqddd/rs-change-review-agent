"""ChangeFormerV6 with the pre-existing LEVIR building checkpoint."""
from contextlib import redirect_stdout
from pathlib import Path
import sys

# Import the compiled scipy.io modules before the stdio threads start on Windows.
with redirect_stdout(sys.stderr):
    import scipy.io

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mcp_services.common import InferenceService, build_server, resolve_weight
from mcp_services.legacy_backend import DetectorAdapter, select_device, verify_weight


def load(weight, device):
    from algorithms.changeformer.inference import ChangeFormer

    verify_weight(weight, "db0dd783c3c3f27d02f55f24fa8199d2b2b47c422c7f7bd2e4d96e2fa65d69f2")
    return DetectorAdapter(ChangeFormer(weight, select_device(device)), upstream="wgcban/ChangeFormer",
                           architecture="ChangeFormerV6, embed_dim=256",
                           preprocessing="native RGB256; ToTensor and normalize to [-1,1]")


service = InferenceService(algorithm="ChangeFormer-LEVIR", task="building_change", training_dataset="LEVIR-CD",
                           weight_path=resolve_weight("changeformer", "best_ckpt.pt",
                                                      ROOT / "algorithms/changeformer/checkpoints/best_ckpt.pt"),
                           backend_factory=load)
mcp = build_server(service, "rs_changeformer_levir_mcp", "rs_changeformer_levir_detect_buildings",
                   "Detect building changes with the LEVIR-CD ChangeFormerV6 checkpoint on aligned RGB256 PNG/JPEG. "
                   "Returns a binary building-change candidate mask.")

if __name__ == "__main__":
    mcp.run(transport="stdio")
