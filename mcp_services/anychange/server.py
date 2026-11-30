"""Offline official AnyChange v1 SAM ViT-B automatic and point-query tools."""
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
mcp=FastMCP('rs_anychange_mcp',instructions='Official AnyChange v1+SAM ViT-B class-agnostic optical change proposals. Requires aligned fully valid 256x256 RGB GeoTIFFs. Supports automatic mode or one original-image xy point with before/after identity. No semantic class, calibrated probability, registration, training or online downloads.')
_lock=threading.Lock()


def _run(analysis_manifest,output_dir,query):
    try:
        with _lock,redirect_stdout(sys.stderr):
            from algorithms.anychange.inference import run_manifest
            return InferenceResult(**run_manifest(analysis_manifest,output_dir,query=query))
    except Exception as exc:raise ToolError(f'AnyChange T18: {type(exc).__name__}: {exc}') from exc


@mcp.tool(name='rs_anychange_detect_candidates',annotations=ToolAnnotations(title='Generate class-agnostic optical change candidates',readOnlyHint=False,destructiveHint=False,idempotentHint=False,openWorldHint=False))
def detect(analysis_manifest:str=Field(description='Absolute local task=anychange_optical manifest with dated aligned fully valid RGB GeoTIFFs, 0/1 QA and named experimental policy; omit point for automatic mode.'),
           output_dir:str=Field(description='Absolute local output directory; a unique child directory is created.'))->InferenceResult:
    """Run official automatic AnyChange latent matching. Return overlapping candidate Mask set, union GeoTIFF and raw matching scores; no building/forest labels or calibrated probability."""
    return _run(analysis_manifest,output_dir,False)


@mcp.tool(name='rs_anychange_query_point',annotations=ToolAnnotations(title='Query optical change candidates from one temporal point',readOnlyHint=False,destructiveHint=False,idempotentHint=False,openWorldHint=False))
def query(analysis_manifest:str=Field(description='Absolute local T18 manifest including point={x,y,temporal:before|after,coordinate_system:pixel_xy_zero_based}; coordinates are in the original 256x256 image, x=column,y=row.'),
          output_dir:str=Field(description='Absolute local output directory; a unique child directory is created.'))->InferenceResult:
    """Run official single-point AnyChange object-centric latent matching. Point time identity and bounds are mandatory; absent usable SAM query proposal is an actionable error, not a no-change result."""
    return _run(analysis_manifest,output_dir,True)


@mcp.resource('rs://capabilities/anychange')
def capabilities()->str:
    from algorithms.anychange.backend import checkpoint_profile
    p=checkpoint_profile()
    return json.dumps({'schema_version':'0.1','task_id':'T18','algorithm':'official AnyChange v1 + SAM ViT-B',
        'tools':['rs_anychange_detect_candidates','rs_anychange_query_point'],'supported_devices':['cpu','cuda'],
        'input_kind':'aligned_optical_rgb_manifest','input_size':[256,256],'requires_fully_valid_crop':True,
        'point_coordinates':'original pixel xy zero-based, x=column,y=row; explicit before/after temporal identity',
        'output_artifacts':['mask_label','valid_mask','candidate_masks','candidate_metadata','run_record'],
        'candidate_masks_may_overlap':True,'score_kind':'negative_cosine_similarity','calibrated_confidence':False,
        'semantic_classes':False,'candidate_count_is_object_count':False,'checkpoint_available':p['available'],'checkpoint_sha256':p['sha256'],
        'sam_encoder_internal_size':[1024,1024],'automatic_registration_or_resampling':False,
        'training_tool_exposed':False,'online_data_access':False,'vit_h_implemented':False,'independent_domain_accuracy_validated':False})


if __name__=='__main__':
    with redirect_stdout(sys.stderr):
        import torch
        import torchvision
        import rasterio
        import scipy
        import skimage
        # Native thread-pool configuration and lazy SciPy/skimage/SAM imports
        # must complete in the main thread before AnyIO dispatches model calls.
        torch.set_num_threads(1)
        sys.path.insert(0,str(ROOT/'algorithms/anychange/vendor'))
        from torchange.models.segment_any_change.anychange import AnyChange
    mcp.run(transport='stdio')
