"""T09 inference-only dNBR service; CPU, georeferenced manifests, no neural weights."""
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field
from mcp_services.common import InferenceResult

mcp = FastMCP('rs_burn_change_mcp', instructions='Local CPU spectral-change baseline. Requires aligned calibrated NIR/SWIR2 GeoTIFFs, observation dates and explicit quality masks. Ordinary RGB images are unsupported. Outputs are unvalidated candidates, not severity or causal diagnoses.')
_lock = threading.Lock()


@mcp.tool(name='rs_dnbr_detect_burn_changes', annotations=ToolAnnotations(
    title='Compute dNBR burn-change candidates', readOnlyHint=False, destructiveHint=False,
    idempotentHint=False, openWorldHint=False))
def detect(analysis_manifest: str = Field(description='Absolute local JSON manifest: task=burn_change_dnbr, sensor, before/after dates, NIR/SWIR2 band paths/names/scales/offsets and 0/1 quality masks, named policy path.'),
           output_dir: str = Field(description='Absolute local output directory; a unique child directory is created.')) -> InferenceResult:
    """Compute pre/post NBR, unscaled dNBR and a provisional threshold Mask, preserving GeoTIFF grid/NoData. Requires supported optical spectral bands; rejects RGB, mixed grids/units/dates. No learned weights, severity classes or independent accuracy guarantee."""
    try:
        with _lock, redirect_stdout(sys.stderr):
            from algorithms.burn_change.inference import run_manifest
            return InferenceResult(**run_manifest(analysis_manifest, output_dir))
    except Exception as exc:
        raise ToolError(f'dNBR: {type(exc).__name__}: {exc}') from exc


@mcp.resource('rs://capabilities/burn_change')
def capabilities() -> str:
    return json.dumps({'schema_version':'0.1','task_id':'T09','algorithm':'dNBR',
        'tool_name':'rs_dnbr_detect_burn_changes','supported_devices':['cpu'],'gpu_required':False,
        'input_kind':'georeferenced_spectral_manifest','input_modalities':['optical_NIR_SWIR2'],
        'sensors':['Sentinel-2','Landsat-8','Landsat-9'],'required_inputs':['before/after NIR and SWIR2','date','scale/offset','quality masks','same CRS/grid','named experimental policy'],
        'output_artifacts':['nbr_before','nbr_after','dnbr','mask_label','valid_mask','run_record'],
        'mask_labels':{'0':'below_threshold','1':'burn_change_candidate','255':'invalid'},
        'quantity_units':'unscaled dNBR, dimensionless','area_unit':'pixel',
        'threshold_calibrated':False,'independent_domain_accuracy_validated':False,
        'reports_burn_severity':False,'reports_building_damage':False,'training_tool_exposed':False,
        'automatic_registration_or_resampling':False,'maximum_pixels':16777216,
        'online_data_access':False,'weights':'not_applicable'})


if __name__=='__main__':
    mcp.run(transport='stdio')
