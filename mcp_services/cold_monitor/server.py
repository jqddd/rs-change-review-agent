"""T16 official COLD dense-history retrospective point MCP service."""
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import threading
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field
from mcp_services.common import InferenceResult
mcp=FastMCP('rs_cold_monitor_mcp',instructions='Official native COLD six-band flexible API for dense optical point-history retrospective segmentation. Requires dated scaled reflectance, QA, as_of and frozen policy. Not online S-CCD, annual LandTrendr, full-raster classification or causal diagnosis.')
_lock=threading.Lock()

@mcp.tool(name='rs_cold_detect_historical_breaks',annotations=ToolAnnotations(title='Detect retrospective optical time-series breakpoints',readOnlyHint=False,destructiveHint=False,idempotentHint=False,openWorldHint=False))
def detect(analysis_manifest:str=Field(description='Absolute local T16 manifest: schema0.1/task historical_cold, point/sensor/grid/band/unit identity, safe NPZ dates/values[N,6]/cfmask QA, ISO as_of and named experimental policy with SHA256.'),
        output_dir:str=Field(description='Absolute local output directory; each run creates a unique child directory.'))->InferenceResult:
    """Run official pyxccd COLD on dense six-band optical history and return native segments, break evidence and supported fitted trajectories. No thermal zero padding, neural weights, online state update, annual segmentation or confirmed disturbance cause."""
    try:
        with _lock,redirect_stdout(sys.stderr):
            from algorithms.cold_monitor.inference import run_manifest
            return InferenceResult(**run_manifest(analysis_manifest,output_dir))
    except Exception as exc:raise ToolError(f'T16 COLD: {type(exc).__name__}: {exc}') from exc

@mcp.resource('rs://capabilities/cold_monitor')
def capabilities()->str:
    return json.dumps({'schema_version':'0.1','task_id':'T16','algorithm':'official pyxccd COLD flexible six-band',
        'tool_name':'rs_cold_detect_historical_breaks','supported_devices':['cpu'],'gpu_applicable':False,
        'input_kind':'dense_optical_point_time_series_manifest','bands':['blue','green','red','nir','swir1','swir2'],
        'units':'reflectance_scaled_10000','requires_qa':True,'thermal_band_used':False,'minimum_clear_observations':48,'minimum_history_days':730,
        'output_artifacts':['native_segments','segments','trajectory','breakpoints','run_record'],
        'analysis_type':'retrospective','native_change_prob_is_calibrated':False,
        'reports_causal_forest_loss':False,'reports_validated_recovery':False,'empirical_categories':'uncalibrated spectral hypotheses only',
        'whole_raster_implemented':False,'online_update_implemented':False,'online_route':'T07 S-CCD',
        'annual_landtrendr_implemented':False,'gee_connected':False,'training_tool_exposed':False,'online_data_access':False,
        'independent_domain_accuracy_validated':False})

if __name__=='__main__':
    with redirect_stdout(sys.stderr):import pyxccd
    mcp.run(transport='stdio')
