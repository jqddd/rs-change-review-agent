"""Local CPU Prithvi BurnScars MCP service with lazy TerraTorch/model imports."""
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys,threading,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key,os.environ.get('RS_NUM_THREADS','4'))
with redirect_stdout(sys.stderr):
    import scipy.stats
    import scipy.spatial
    import scipy.ndimage
if os.environ.get('RS_MCP_DEBUG_STACK_SECONDS'):
    import faulthandler
    faulthandler.dump_traceback_later(int(os.environ['RS_MCP_DEBUG_STACK_SECONDS']),repeat=True,file=sys.stderr)
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field
from mcp_services.common import InferenceResult
mcp=FastMCP('rs_prithvi_burn',instructions='Offline single-date HLS BurnScars segmentation with official task weights. CPU-only isolated TerraTorch runtime. Does not measure burn severity or prove event-date changes.')
_lock=threading.Lock()
@mcp.tool(name='rs_prithvi_segment_burn_scars',annotations=ToolAnnotations(title='Segment HLS burn scars',readOnlyHint=False,destructiveHint=False,idempotentHint=False,openWorldHint=False))
def detect(analysis_manifest:str=Field(description='Absolute schema0.1 task=prithvi_burn_scars JSON; observation date,sensor=HLS.S30/HLS.L30,processing_profile=HLS_BurnScars,unit=surface_reflectance,path,bands,band_ids=[BLUE,GREEN,RED,NIR_NARROW,SWIR_1,SWIR_2],scale,offset,valid_mask. Native512x512 six-band georeferenced GeoTIFF.'),output_dir:str=Field(description='Absolute output directory; creates unique child.'))->InferenceResult:
    """Run official Prithvi EO2 300M UNet BurnScars task weights on a single prepared HLS observation. Return burn-scar candidate labels0/1/255 and validity in original grid. Not a generic two-image detector; no event date, severity or calibrated confidence inference."""
    try:
        with _lock,redirect_stdout(sys.stderr):
            from algorithms.prithvi_burn.inference import run_manifest
            return InferenceResult(**run_manifest(analysis_manifest,output_dir))
    except Exception as exc:raise ToolError(f'Prithvi BurnScars: {type(exc).__name__}: {exc}') from exc
@mcp.resource('rs://capabilities/prithvi_burn')
def capabilities()->str:
    return json.dumps({'schema_version':'0.1','task_id':'T09','algorithm':'Prithvi EO2 300M UNet BurnScars','tool_name':'rs_prithvi_segment_burn_scars','training_dataset':'HLS BurnScars author splits','requires_model_weights':True,'weights_present':(ROOT/'RS-Weight/prithvi_burn/Prithvi_EO_V2_300M_BurnScars.pt').is_file(),'supported_devices':['cpu'],'input_dates':1,'input_size':[512,512],'input_bands':['BLUE','GREEN','RED','NIR_NARROW','SWIR_1','SWIR_2'],'input_sensor':['HLS.S30','HLS.L30'],'input_unit':'surface_reflectance','input_kind':'absolute_local_json_manifest','automatic_resize':False,'outputs':['mask_label','valid_mask','run_record'],'reports_burn_severity':False,'reports_new_burn_event':False,'independent_domain_accuracy_validated':False,'training_tool_exposed':False})
if __name__=='__main__':mcp.run(transport='stdio')
