"""Official local MATLAB IRG-McS MCP bridge; no surrogate algorithm."""
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import threading
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field
from mcp_services.common import InferenceResult

mcp=FastMCP('rs_irg_mcs_mcp',instructions='Local official MATLAB IRG-McS for prepared aligned heterogeneous image crops. Requires MATLAB and toolboxes plus original graphCut MEX. No Python substitute, training or automatic data download. Fully valid crops only.')
_lock=threading.Lock()

@mcp.tool(name='rs_irg_mcs_detect_heterogeneous_changes',annotations=ToolAnnotations(title='Detect class-agnostic heterogeneous changes with IRG-McS',readOnlyHint=False,destructiveHint=False,idempotentHint=False,openWorldHint=False))
def detect(analysis_manifest:str=Field(description='Absolute local JSON manifest: task heterogeneous_irg_mcs, dated before/after modality/sensor/bands with explicit units scale offset, same georeferenced grid, fully valid 0/1 masks and named experimental graph policy.'),output_dir:str=Field(description='Absolute local output directory; each run creates a unique child directory.')) -> InferenceResult:
    """Run official MATLAB superpixel/robust graph/MRF co-segmentation and return native binary change Mask and bidirectional difference GeoTIFFs. Reject missing pixels, unsupported units or absent native runtime. Results are not semantic change classes or calibrated confidence."""
    try:
        with _lock,redirect_stdout(sys.stderr):
            from algorithms.irg_mcs.inference import run_manifest
            return InferenceResult(**run_manifest(analysis_manifest,output_dir))
    except Exception as exc:raise ToolError(f'IRG-McS T13: {type(exc).__name__}: {exc}') from exc

@mcp.resource('rs://capabilities/irg_mcs')
def capabilities()->str:
    from algorithms.irg_mcs.inference import runtime_status
    return json.dumps({'schema_version':'0.1','task_id':'T13','algorithm':'official MATLAB IRG-McS',
        'tool_name':'rs_irg_mcs_detect_heterogeneous_changes','supported_devices':['cpu'],'gpu_applicable':False,
        'input_kind':'georeferenced_heterogeneous_manifest','modalities':['optical','sar_positive_linear_power'],
        'input_size_limits':[32,512],'requires_fully_valid_crop':True,'runtime':runtime_status(),
        'mask_labels':{'0':'unchanged_candidate','1':'change_candidate','255':'invalid'},
        'difference_is_probability':False,'reports_semantic_classes':False,
        'automatic_registration_or_resampling':False,'online_data_access':False,'training_tool_exposed':False,
        'independent_domain_accuracy_validated':False,'policy_calibrated':False})

if __name__=='__main__':
    with redirect_stdout(sys.stderr):
        import scipy.io
        import rasterio
    mcp.run(transport='stdio')
