"""T10 inference-only BBUnet landslide MCP service."""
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

mcp = FastMCP('rs_bbunet_mcp', instructions=(
    'Offline new-landslide inference using an official task checkpoint. Requires aligned '
    'Sentinel-2 L2A spectral bands plus elevation/slope/aspect, encoded into four model channels, dates and explicit valid masks. '
    'Ordinary RGB pairs, missing terrain, susceptibility prediction and building damage are unsupported.'))
_lock = threading.Lock()


@mcp.tool(name='rs_bbunet_detect_new_landslides', annotations=ToolAnnotations(
    title='Detect new landslide candidates with BBUnet', readOnlyHint=False,
    destructiveHint=False, idempotentHint=False, openWorldHint=False))
def detect(analysis_manifest: str = Field(description=(
        'Absolute path to a local T10 JSON manifest with before/after Sentinel-2 L2A bands, '
        'dates, scale/offset, prepared elevation/slope/aspect layers, valid masks and experimental policy.')),
        output_dir: str = Field(description='Absolute local output directory; each call creates a unique child directory.')) -> InferenceResult:
    """Run the pinned BBUnet landslide checkpoint, preserve GeoTIFF grid and NoData, and return probability and threshold Mask. No RGB fallback, training, download, resampling or guaranteed real-scene accuracy."""
    try:
        with _lock, redirect_stdout(sys.stderr):
            from algorithms.bbunet.inference import run_manifest
            return InferenceResult(**run_manifest(analysis_manifest, output_dir))
    except Exception as exc:
        raise ToolError(f'BBUnet T10: {type(exc).__name__}: {exc}') from exc


@mcp.resource('rs://capabilities/bbunet')
def capabilities() -> str:
    from algorithms.bbunet.backend import checkpoint_profile
    profile = checkpoint_profile(require_available=False)
    return json.dumps({
        'schema_version':'0.1', 'task_id':'T10', 'algorithm':'BBUnet',
        'tool_name':'rs_bbunet_detect_new_landslides',
        'input_kind':'georeferenced_multispectral_terrain_manifest',
        'sensor':'Sentinel-2 L2A', 'supported_devices':['cpu','cuda'],
        'input_bands':profile.get('bands'), 'input_size':profile.get('input_size'),
        'terrain_inputs':['elevation_metre','slope_degree','aspect_degree_clockwise_from_north'],
        'terrain_model_channels':['elevation/3000','slope/90','(sin(aspect*pi/360)+1)/2','(cos(aspect*pi/360)+1)/2'],
        'required_inputs':['pre/post event dates','same projected 10m grid','explicit quality masks','per-band scale/offset','all terrain layers','named experimental policy'],
        'output_artifacts':['landslide_probability','mask_label','valid_mask','run_record'],
        'mask_labels':{'0':'below_threshold','1':'new_landslide_candidate','255':'invalid'},
        'checkpoint_available':profile.get('available',False),
        'checkpoint_sha256':profile.get('sha256'), 'threshold_calibrated':False,
        'threshold_comparison':'probability_strictly_greater_than_policy_threshold',
        'independent_domain_accuracy_validated':False,
        'automatic_registration_or_resampling':False,
        'automatic_dem_derivation':False, 'training_tool_exposed':False,
        'online_data_access':False, 'reports_landslide_susceptibility':False,
        'reports_building_damage':False, 'reports_landslide_cause':False})


if __name__ == '__main__':
    # Initialize native modules in the main thread before FastMCP's worker threads.
    with redirect_stdout(sys.stderr):
        import torch
        import rasterio
        from algorithms.bbunet.model import build_model
    mcp.run(transport='stdio')
