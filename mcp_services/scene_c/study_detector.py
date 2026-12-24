"""Observe one original model forward without changing its inference or mask."""
from pathlib import Path
import sys, os
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mcp.server.fastmcp import FastMCP
from mcp_services.common import sha256, InferenceResult
from PIL import Image
import numpy as np

alias = sys._xoptions.get("study_detector")
if alias == "tinycd":
    from mcp_services.tinycd.server import service
    pin = "743645b87199c96bd0c3271ae5df6f0918b3f1d84618dfb9396843ca08ee4a3e"
    name = "rs_tinycd_detect_buildings"
elif alias == "snunet":
    from mcp_services.snunet.server import service
    pin = "314d74b0b16261e6d0917b995673de660c7b13e02e475aeec019dca9e98ef671"
    name = "rs_snunet_c16_detect_buildings"
else:
    raise ValueError("unknown study detector")

assert sha256(service.weight_path) == pin and os.environ.get("RS_DEVICE") == "cpu"
mcp = FastMCP("scene_study_"+alias)
original = service.backend_factory
latest = []
def tap(module, inputs, output):
    p = output[0,0] if alias == "tinycd" else output.softmax(dim=1)[0,1]
    latest.append(p.detach().cpu().numpy().copy())

def factory(weight, device):
    model = original(weight, device)
    detector = model.model if alias == "tinycd" else model.detector
    detector.model.register_forward_hook(tap)
    return model

service.backend_factory = factory

@mcp.tool(name=name)
async def run(image_before: str, image_after: str, output_dir: str) -> InferenceResult:
    """Run the pinned detector once. Store soft scores alongside the unchanged binary mask."""
    latest.clear()
    result = service.run(image_before, image_after, output_dir)
    if len(latest) != 1:
        raise ValueError("Expected one model forward")
    p = latest.pop()
    if p.shape != (256,256) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("Bad probability map")
    info = result.model_dump()
    path = Path(next(m["path"] for m in info["artifacts"] if m["kind"] == "mask_label"))
    with Image.open(path) as image:
        mask = np.asarray(image)
        if np.any((mask != (p > .5)) & (np.abs(p-.5) > 1e-6)):
            raise ValueError("Mask differs from original model")
    np.save(path.with_name("probability.npy"),p,allow_pickle=False)
    return result

if __name__ == "__main__":
    mcp.run(transport="stdio")
