"""T15 CPU-only hyperspectral CVA stdio service."""
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import threading
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
with redirect_stdout(sys.stderr):
    from algorithms.hyperspectral_cva.inference import run_manifest
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field
from mcp_services.common import InferenceResult
mcp=FastMCP('rs_hyperspectral_cva_mcp',instructions='Local untrained hyperspectral reflectance CVA baseline. Requires matched wavelengths/FWHM/order and radiometric harmonization, shared good-band intersection, aligned GeoTIFFs and explicit QA. Produces class-agnostic spectral candidates, not semantic labels or calibrated confidence.')
_lock=threading.Lock()


@mcp.tool(name='rs_cva_detect_hyperspectral_changes',annotations=ToolAnnotations(title='Detect hyperspectral CVA change candidates',readOnlyHint=False,destructiveHint=False,idempotentHint=False,openWorldHint=False))
def detect(analysis_manifest:str=Field(description='Absolute local T15 JSON: task=hyperspectral_cva, before/after dated hyperspectral reflectance bands with wavelength_nm/fwhm_nm/good_band/scale/offset, matching sensor/harmonization, QA, intersection band_policy, physical_reflectance normalization and named experimental policy.'),
           output_dir:str=Field(description='Absolute local output directory; each call creates a unique child directory.'))->InferenceResult:
    """Compute retained-band Euclidean spectral-change magnitude, signed band differences, Otsu-or-fixed candidate Mask and validity, preserving GeoTIFF coordinates/NoData. No learned weights, automatic spectral resampling or semantics."""
    try:
        with _lock,redirect_stdout(sys.stderr):return InferenceResult(**run_manifest(analysis_manifest,output_dir))
    except Exception as exc:raise ToolError(f'T15 hyperspectral CVA: {type(exc).__name__}: {exc}') from exc


@mcp.resource('rs://capabilities/hyperspectral_cva')
def capabilities()->str:
    return json.dumps({'schema_version':'0.1','task_id':'T15','algorithm':'CVA L2 + experimental Otsu/fixed threshold',
        'tool_name':'rs_cva_detect_hyperspectral_changes','input_kind':'matched_wavelength_hyperspectral_geotiff_manifest',
        'supported_devices':['cpu'],'gpu_applicable':False,'requires_model_weights':False,
        'input_band_count':[8,512],'minimum_retained_bands':8,'wavelength_unit':'nm','wavelength_range_nm':[300,2600],'bandwidth_unit':'nm','input_unit':'surface_reflectance',
        'normalization':'physical_reflectance only; no per-date image standardization','good_band_strategy':'intersection plus explicit exclusions',
        'outputs':['cva_magnitude','spectral_difference','mask_label','valid_mask','run_record'],
        'mask_labels':{'0':'below_threshold','1':'spectral_change_candidate','255':'invalid'},
        'threshold_calibrated':False,'independent_domain_accuracy_validated':False,'difference_is_probability':False,
        'automatic_registration_or_resampling':False,'spectral_resampling_or_harmonization':False,
        'reports_semantic_classes':False,'training_tool_exposed':False,'online_data_access':False,
        'maximum_pixels':1048576,'maximum_retained_values':16777216,'hypersigma_finetuned_backend':False})


if __name__=='__main__':mcp.run(transport='stdio')
