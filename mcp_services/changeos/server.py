"""T11 local offline ChangeOS-r18 building damage MCP service."""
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

mcp=FastMCP('rs_changeos_mcp',instructions='Offline official ChangeOS-r18 disaster building localization and damage classes. Requires paired aligned 1024x1024 RGB uint8 GeoTIFFs, explicit quality masks and event dates. No ordinary building-change or SAR inference, training or downloads.')
_lock=threading.Lock()

@mcp.tool(name='rs_changeos_assess_building_damage',annotations=ToolAnnotations(title='Assess building damage with ChangeOS-r18',readOnlyHint=False,destructiveHint=False,idempotentHint=False,openWorldHint=False))
def assess(analysis_manifest:str=Field(description='Absolute local JSON manifest: task=building_damage_changeos, before/after RGB paths, dates, band_order, 0..255 units, quality masks, event_date and fixed author policy_path.'),
           output_dir:str=Field(description='Absolute local directory; each call creates a unique run subdirectory.'))->InferenceResult:
    """Run pinned official ChangeOS-r18 TorchScript, apply author object voting, and save georeferenced building/damage/valid Masks. Damage classes1..4;255invalid. No inference accuracy guarantee or automatic resampling."""
    try:
        with _lock,redirect_stdout(sys.stderr):
            from algorithms.changeos.inference import run_manifest
            return InferenceResult(**run_manifest(analysis_manifest,output_dir))
    except Exception as exc:raise ToolError(f'ChangeOS T11: {type(exc).__name__}: {exc}') from exc

@mcp.resource('rs://capabilities/changeos')
def capabilities()->str:
    from algorithms.changeos.backend import checkpoint_profile
    profile=checkpoint_profile()
    return json.dumps({'schema_version':'0.1','task_id':'T11','algorithm':'ChangeOS-r18',
        'tool_name':'rs_changeos_assess_building_damage','input_kind':'georeferenced_RGB_disaster_manifest',
        'input_size':[1024,1024],'channels':['R','G','B'],'pixel_units':'uint8 DN 0..255',
        'required_inputs':['before/after aligned georeferenced RGB','pre/post/event dates','explicit 0/1 valid masks','named author policy'],
        'supported_devices':['cpu','cuda'],'checkpoint_available':profile['available'],'checkpoint_sha256':profile['sha256'],
        'output_artifacts':['building_mask','damage_class','valid_mask','run_record'],
        'building_labels':{'0':'background','1':'building','255':'invalid'},
        'damage_labels':{'0':'background','1':'no_damage','2':'minor_damage','3':'major_damage','4':'destroyed','255':'invalid'},
        'postprocessing':'8-connected object vote weights [8,38,25,11]; invalid excluded first',
        'independent_domain_accuracy_validated':False,'outputs_calibrated_probabilities':False,
        'automatic_registration_or_resampling':False,'whole_scene_tiling':False,'online_data_access':False,
        'training_tool_exposed':False,'accepts_SAR':False,'reports_building_change_mask':False})

if __name__=='__main__':
    with redirect_stdout(sys.stderr):
        import torch
        import rasterio
        from algorithms.changeos.backend import object_vote
    mcp.run(transport='stdio')
