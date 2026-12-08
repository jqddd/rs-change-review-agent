"""SNUNet C16 and CDD C32 stdio MCP endpoints."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mcp_services.common import InferenceService, build_server, register_detector, resolve_weight
from mcp_services.legacy_backend import DetectorAdapter, select_device


def load(weight, device, profile):
    from algorithms.snunet.inference import SNUNet

    detector = SNUNet(weight, select_device(device), profile=profile)
    return DetectorAdapter(detector, configuration=detector.configuration,
                           upstream_commit=detector.upstream_commit)


CHECKPOINTS = ROOT / "algorithms/snunet/checkpoints"
service = InferenceService(algorithm="SNUNet-C16", task="building_change", training_dataset="LEVIR-CD",
                           weight_path=resolve_weight("snunet", "snunet_levir_c16.pth",
                                                      CHECKPOINTS / "snunet_levir_c16.pth"),
                           backend_factory=lambda weight, device: load(weight, device, "levir_c16"))
mcp = build_server(service, "rs_snunet_mcp", "rs_snunet_c16_detect_buildings",
                   "Detect building changes with Open-CD SNUNet C16 LEVIR-CD weights on aligned RGB256 PNG/JPEG. "
                   "Uses native tile inference and returns a binary candidate mask.")

cdd_root = Path(os.environ.get("RS_WEIGHTS_ROOT", ROOT / "RS-Weight")) / "snunet" / "snunet_cdd.pth"
cdd = InferenceService(algorithm="SNUNet-C32", task="mixed_landcover_change", training_dataset="CDD",
                       weight_path=(cdd_root if cdd_root.is_file() else CHECKPOINTS / "snunet_cdd.pth").resolve(),
                       backend_factory=lambda weight, device: load(weight, device, "cdd_c32"))
register_detector(mcp, cdd, "rs_snunet_cdd_detect_changes",
                  "Detect general optical changes with SNUNet C32 CDD weights on aligned RGB256 PNG/JPEG. "
                  "Returns a binary candidate mask with no class attribution.")

if __name__ == "__main__":
    mcp.run(transport="stdio")
