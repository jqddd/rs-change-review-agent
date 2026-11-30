"""T14 offline 13-band FC-Siam-diff service; no training or fusion endpoints."""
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

mcp=FastMCP('rs_fc_siam_diff_mcp',instructions='T14 restricted urban-change inference: 13-band Sentinel-2 L1C including B10, supplied full-scene normalization contexts, a 96x96 window and explicit QA. Published reproduction OSCD checkpoint. No L2A zero padding, RGB shortcut, training, fusion or independent accuracy guarantee.')
_lock=threading.Lock()


@mcp.tool(name='rs_fc_siam_diff_detect_urban_changes',annotations=ToolAnnotations(
    title='Detect multispectral urban-change candidates',readOnlyHint=False,destructiveHint=False,idempotentHint=False,openWorldHint=False))
def detect(analysis_manifest:str=Field(description='Absolute local T14 manifest with before/after L1C 13-band GeoTIFF references, dates, scale/offset, QA, normalization_context, 96x96 window and named experimental policy.'),
           output_dir:str=Field(description='Absolute local output directory; each call creates a unique child directory.'))->InferenceResult:
    """Run the pinned published OSCD FC-Siam-diff checkpoint, using full-scene scalar normalization before cropping. Return georeferenced probability, binary Mask and valid area. Does not implement multisensor fusion or the planned 10-band model."""
    try:
        with _lock,redirect_stdout(sys.stderr):
            from algorithms.fc_siam_diff.inference import run_manifest
            return InferenceResult(**run_manifest(analysis_manifest,output_dir))
    except Exception as exc:raise ToolError(f'T14 FC-Siam-diff: {type(exc).__name__}: {exc}') from exc


@mcp.resource('rs://capabilities/fc_siam_diff')
def capabilities()->str:
    from algorithms.fc_siam_diff.backend import checkpoint_profile
    p=checkpoint_profile()
    return json.dumps({'schema_version':'0.1','task_id':'T14','algorithm':'FC-Siam-diff',
        'tool_name':'rs_fc_siam_diff_detect_urban_changes','supported_devices':['cpu','cuda'],
        'configuration':p['configuration'],'input_kind':'multispectral_scene_window_manifest','processing_level':'Sentinel-2 L1C',
        'bands':p['bands'],'native_resolution_m':p['native_resolution_m'],'output_grid_resolution_m':10,'input_size':[96,96],
        'maximum_context_pixels':1048576,'normalization':'one scalar mean/std per date over supplied scene across all channels before cropping',
        'mask_labels':{'0':'no_urban_change_candidate','1':'urban_change_candidate','255':'invalid'},
        'checkpoint_available':p['available'],'checkpoint_sha256':p['sha256'],'weight_publisher':p['upstream']['weight_publisher'],
        'original_author_checkpoint':False,'independent_domain_accuracy_validated':False,'automatic_resampling':False,
        'automatic_registration':False,'whole_scene_tiling':False,'training_tool_exposed':False,'online_data_access':False,
        'planned_10_band_model_ready':False,'s1_s2_fusion_implemented':False})


if __name__=='__main__':
    with redirect_stdout(sys.stderr):
        import torch
        import rasterio
    mcp.run(transport='stdio')
