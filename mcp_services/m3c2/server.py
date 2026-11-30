"""T17 original CloudCompare M3C2 inference-only service."""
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
mcp=FastMCP('rs_m3c2_mcp',instructions='Original native CloudCompare M3C2 on aligned same-frame metre point clouds. Returns point coordinates, signed distance, native uncertainty/significance and support validity. No semantic classes, automatic registration, neural model, reliable volume or 2D Mask.')
_lock=threading.Lock()

@mcp.tool(name='rs_m3c2_detect_geometric_changes',annotations=ToolAnnotations(title='Detect significant point-cloud geometry changes',readOnlyHint=False,destructiveHint=False,idempotentHint=False,openWorldHint=False))
def detect(analysis_manifest:str=Field(description='Absolute local JSON manifest task=pointcloud_m3c2, dated before/after XYZ CSVs, identical explicit coordinate frame/metre units, registration error/source and named experimental M3C2 scales/search/normal policy.'),output_dir:str=Field(description='Absolute local output directory; each call creates a unique child directory.'))->InferenceResult:
    """Run the verified original M3C2 CLI, preserving before-cloud point index and XYZ, native signed distance/LOD95/significance and invalid support. Requires CloudCompare M3C2; no substitute algorithm or semantic/volume claim."""
    try:
        with _lock,redirect_stdout(sys.stderr):
            from algorithms.m3c2.inference import run_manifest
            return InferenceResult(**run_manifest(analysis_manifest,output_dir))
    except Exception as exc:raise ToolError(f'T17 M3C2: {type(exc).__name__}: {exc}') from exc

@mcp.resource('rs://capabilities/m3c2')
def capabilities()->str:
    from algorithms.m3c2.inference import runtime_status
    return json.dumps({'schema_version':'0.1','task_id':'T17','algorithm':'original CloudCompare M3C2',
        'tool_name':'rs_m3c2_detect_geometric_changes','runtime':runtime_status(),'supported_devices':['cpu'],'gpu_applicable':False,
        'input_kind':'aligned_xyz_csv_manifest','units':'metre','maximum_points_per_cloud':200000,
        'normal_modes':['vertical_positive_z','estimated_preferred_positive_z'],
        'output_artifacts':['point_changes','native_output','native_parameters','native_log','run_record'],
        'labels':{'0':'not_significant','1':'significant_geometry_change','255':'invalid_or_insufficient_support'},
        'distance_uncertainty':'original M3C2 LOD95, not calibrated classification confidence',
        'semantic_classes':False,'object_classes':False,'reliable_volume':False,'automatic_registration':False,
        'training_tool_exposed':False,'online_data_access':False,'independent_scene_accuracy_validated':False})

if __name__=='__main__':mcp.run(transport='stdio')
