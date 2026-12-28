"""DDPM-CD official LEVIR-CD pair of checkpoints."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mcp_services.common import InferenceService, build_server, resolve_weight, sha256
from mcp_services.legacy_backend import DetectorAdapter, select_device

CHECKPOINTS = ROOT / "algorithms/ddpm_cd/checkpoints"
DIFFUSION_FILE = "diffusion-model-I190000_E97_gen.pth"
CHANGE_FILE = "cd-levir-50-100-400-best_cd_model_gen.pth"
central = Path(os.environ.get("RS_WEIGHTS_ROOT", ROOT / "RS-Weight")) / "ddpm_cd" / DIFFUSION_FILE
diffusion = Path(os.environ.get("RS_DIFFUSION_PATH",
                                central if central.is_file() else CHECKPOINTS / DIFFUSION_FILE)).resolve()


def load(weight, device):
    from algorithms.ddpm_cd.inference import DDPMCD

    detector = DDPMCD(diffusion, weight, select_device(device), seed=0)
    return DetectorAdapter(detector, configuration=detector.configuration, diffusion_weight_path=str(diffusion),
                           diffusion_weight_sha256=sha256(diffusion))


service = InferenceService(algorithm="DDPM-CD", task="building_change", training_dataset="LEVIR-CD",
                           weight_path=resolve_weight("ddpm_cd", CHANGE_FILE, CHECKPOINTS / CHANGE_FILE),
                           backend_factory=load,
                           capability_overrides={"required_checkpoints": [DIFFUSION_FILE, CHANGE_FILE]})
if not diffusion.is_file():
    service.capability_overrides["available_for_inference"] = False
mcp = build_server(service, "rs_ddpm_cd_mcp", "rs_ddpm_cd_detect_buildings",
                   "Detect building changes with two local DDPM-CD LEVIR-CD checkpoints on aligned RGB256 PNG/JPEG. "
                   "Uses deterministic seed 0 and can have substantial compute and memory cost.")

if __name__ == "__main__":
    mcp.run(transport="stdio")
