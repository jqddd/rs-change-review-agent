"""WHU soft scores for the registered workbench. The original backend returns its own mask."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from mcp.server.fastmcp import FastMCP
from mcp_services.common import sha256,InferenceResult
from mcp_services.tinycd_whu.server import service,EXPECTED_SHA256
from PIL import Image
import numpy as np
if sha256(service.weight_path)!=EXPECTED_SHA256 or os.environ.get("RS_DEVICE")!="cpu":
    raise ValueError("WHU checkpoint or device changed")
mcp=FastMCP("scene_study_tinycd_whu")
factory=service.backend_factory
observed=[]
def capture(module,inputs,output):
    observed.append(output[0,0].detach().cpu().numpy().copy())
def init(weight,device):
    backend=factory(weight,device)
    backend.model.model.register_forward_hook(capture)
    return backend
service.backend_factory=init

@mcp.tool(name="rs_tinycd_whu_detect_buildings")
async def run(image_before:str,image_after:str,output_dir:str)->InferenceResult:
    """Record the exact sigmoid scores of a single CPU inference, preserving the original binary result."""
    observed.clear()
    result=service.run(image_before,image_after,output_dir)
    if len(observed)!=1:raise ValueError("expected one WHU inference")
    p=observed.pop()
    raw=Path(next(x["path"] for x in result.model_dump()["artifacts"] if x["kind"]=="mask_label"))
    if not raw.resolve().is_relative_to(Path(output_dir).resolve()):raise ValueError("unexpected WHU output")
    with Image.open(raw) as f:mask=np.asarray(f)
    if p.shape!=(256,256) or not np.isfinite(p).all() or p.min()<0 or p.max()>1 or not np.array_equal(mask,p>.5):
        raise ValueError("WHU probability and binary grid disagree")
    np.save(raw.with_name("probability.npy"),p,allow_pickle=False)
    return result
if __name__=="__main__":mcp.run(transport="stdio")
