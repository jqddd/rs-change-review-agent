"""Local exported-probability T06 MCP service; no network or model training."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
# Load GDAL/rasterio before stdio reader threads, without opening any input data.
from algorithms.dynamicworld_transition.inference import BANDS, DATASET, run_analysis
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field
from mcp_services.common import InferenceResult
import json
import logging

mcp=FastMCP('rs_dynamicworld_transition_mcp',instructions='Local CPU analysis of exported Dynamic World V1 products. Requires dated nine-band probability GeoTIFFs on an aligned projected 10m grid, explicit quality masks and a hash-frozen experimental policy. Outputs candidates, never confirmed permanent/legal land use. No training, tests, or online authentication tools.')


@mcp.tool(name='rs_dynamicworld_detect_crop_conversions',annotations=ToolAnnotations(
    title='Find experimental crop-to-built transition candidates',readOnlyHint=False,
    destructiveHint=False,idempotentHint=False,openWorldHint=False))
def detect(
    analysis_manifest: str=Field(description='Absolute path to local JSON manifest: dated before/after Dynamic World nine-probability-band GeoTIFFs, valid masks, matched seasonal windows, and policy_path/policy_sha256.'),
    output_dir: str=Field(description='Absolute local output directory; a unique run subdirectory is created without changing inputs.'),
) -> InferenceResult:
    """Find persistent crop-to-built candidates from multi-date Dynamic World exports.

    Inputs are probability products, not RGB images, label-only maps or arbitrary Sentinel screenshots.
    Retains CRS/grid, valid area, class maps and observation/persistence evidence. The thresholds are
    explicitly experimental; output does not establish permanent conversion, legal cropland or accuracy.
    This service neither fetches Earth Engine data nor performs Dynamic World neural inference.
    """
    try:
        return InferenceResult(**run_analysis(analysis_manifest,output_dir))
    except Exception as exc:
        logging.getLogger('rs_dynamicworld').exception('T06 local probability analysis failed')
        raise ToolError(f'T06 analysis failed ({type(exc).__name__}): {exc}') from exc


@mcp.resource('rs://capabilities/dynamicworld_transition')
def capabilities() -> str:
    return json.dumps({'schema_version':'0.1','task_id':'T06','algorithm':'DynamicWorldTemporalCropToBuiltPolicy',
        'tool_name':'rs_dynamicworld_detect_crop_conversions','input_kind':'analysis_manifest',
        'dataset':DATASET,'probability_band_order':BANDS,'input_formats':['GeoTIFF probability products','JSON manifest'],
        'input_modality':'exported Sentinel-2-derived Dynamic World probabilities',
        'grid_requirements':'same north-up projected CRS/transform/shape; nominal10m pixel dimensions; explicit valid masks',
        'supported_devices':['cpu'],'gpu_applicable':False,'network_required':False,
        'earth_engine_connected':False,'dynamic_world_local_neural_model_executed':False,
        'training_tool_exposed':False,'output_semantics':'experimental crop-to-built candidate; finite-window persistence evidence only',
        'outputs':['candidate_mask','landcover_before','landcover_after','valid_mask','observation counts','target support counts/spans/fractions'],
        'candidate_nodata':255,'calibration_status':'experimental_unvalidated','independent_domain_accuracy_validated':False,
        'permanent_conversion_confirmed':False,'legal_cropland_identification':False,
        'profile_controls':'manifest policy_path and matching policy_sha256; named policy and all thresholds returned in provenance'})


if __name__=='__main__':
    mcp.run(transport='stdio')
