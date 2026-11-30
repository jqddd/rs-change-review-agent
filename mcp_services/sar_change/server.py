"""T12 prepared same-modality SAR inference-only stdio service."""
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import threading

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
with redirect_stdout(sys.stderr):
    from algorithms.sar_change.inference import run_manifest
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field
from mcp_services.common import InferenceResult

mcp=FastMCP('rs_sar_change_mcp',instructions='Offline CPU analysis of prepared calibrated same-modality SAR GeoTIFF pairs. Declared matching sensor/polarization/geometry and explicit units/quality are required. Outputs are experimental generic backscatter change candidates, never automatic building, flood or cause labels.')
_lock=threading.Lock()


@mcp.tool(name='rs_sar_detect_general_changes',annotations=ToolAnnotations(
    title='Detect general same-modality SAR change candidates',readOnlyHint=False,
    destructiveHint=False,idempotentHint=False,openWorldHint=False))
def detect(analysis_manifest: str=Field(description='Absolute local JSON path: task=sar_general_change, before/after calibrated GeoTIFFs, explicit sigma0/gamma0 and linear_power/db units, compatible sensor/orbit/geometry, dates, scales, validity masks and named experimental policy.'),
           output_dir: str=Field(description='Absolute local output directory; each analysis creates a unique child directory.')) -> InferenceResult:
    """Compute signed after-minus-before dB change, magnitude, directional/Otsu-or-fixed threshold candidates and validity GeoTIFFs. Preserve CRS/grid/NoData. No raw SAR processing, learned weights, semantic change causes or accuracy guarantee."""
    try:
        with _lock,redirect_stdout(sys.stderr):
            return InferenceResult(**run_manifest(analysis_manifest,output_dir))
    except Exception as exc:
        raise ToolError(f'T12 SAR change: {type(exc).__name__}: {exc}') from exc


@mcp.resource('rs://capabilities/sar_change')
def capabilities() -> str:
    return json.dumps({'schema_version':'0.1','task_id':'T12','algorithm':'prepared SAR log-power-ratio/dB difference with experimental threshold policy',
        'tool_name':'rs_sar_detect_general_changes','input_kind':'same_modality_calibrated_sar_manifest',
        'supported_devices':['cpu'],'gpu_applicable':False,'requires_model_weights':False,
        'prepared_sensor_profiles':['Sentinel-1 GeoTIFF','NISAR extracted GeoTIFF'],
        'input_calibration':['sigma0','gamma0'],'input_units':['linear_power','db'],
        'directions':['increase','decrease','both'],'threshold_strategies':['fixed','otsu_with_declared_minimum_db_floor'],
        'default_policy_path':str(ROOT/'configs/policies/sar_change_research_v1.json'),
        'default_minimum_change_db':2.0,'default_calibration_status':'experimental',
        'degenerate_otsu_behavior':'explicit minimum dB floor; logged fallback, not forced histogram splitting',
        'outputs':['signed_change_db','change_magnitude_db','mask_label','direction_label','valid_mask','run_record'],
        'mask_labels':{'0':'below_threshold','1':'sar_change_candidate','255':'invalid'},
        'direction_labels':{'0':'below_threshold','1':'backscatter_increase_candidate','2':'backscatter_decrease_candidate','255':'invalid'},
        'quantity_units':'dB','area_unit':'pixel','threshold_calibrated':False,
        'independent_scene_accuracy_validated':False,'training_tool_exposed':False,
        'automatic_registration_or_resampling':False,'raw_sar_processing':False,'nisar_hdf_isce3_pipeline':False,
        'speckle_filtering':False,'online_data_access':False,'maximum_pixels':4194304,
        'building_or_flood_semantics':False})


if __name__=='__main__':
    mcp.run(transport='stdio')
