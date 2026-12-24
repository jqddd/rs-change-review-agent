"""Workbench-only candidate selection for registered, native-grid estimates."""
import json,sys,os
from pathlib import Path
from typing import Literal
S=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(S))
from mcp.server.fastmcp import FastMCP
from agent_framework.domain_registry import load_registry,digest,PUBLISHED
from agent_framework.tool_selection import select_candidates
from algorithms.domain_review import profile_pair,local_path
from mcp_services.common import InferenceResult
from mcp_services.domain_review.server import save
app=FastMCP("workbench_estimate_selection")

def bound_registry():
    registry=load_registry()
    # Only the path is deployment-specific. The published checksum remains authoritative.
    mac=S.parents[2]/"Change-Agent-Mac"
    for entry in registry["models"].values():
        for f in entry.get("checkpoint_files",[]):
            file=Path(f["path"])
            if file.is_absolute() or ".." in file.parts:continue
            path=(mac/file).resolve()
            if not path.is_file() and file.name=="snunet_cdd.pth":
                path=(mac/"RS-Weight/snunet/snunet_cdd.pth").resolve()
            if path.is_file() and path.is_relative_to(mac):f["path"]=str(path)
    return registry

@app.tool(name="rs_analyze_image_pair")
def analyze(image_before:str,image_after:str,output_dir:str)->InferenceResult:
    """Profile a registered RGB pair on its original grid. No alignment estimation."""
    profile=profile_pair(image_before,image_after,check_alignment=False)
    return save("image_profile",output_dir,profile)

@app.tool(name="rs_select_change_tools")
def select(task_id:str,available_tools:list[str],output_dir:str,
           image_before:str="",image_after:str="",analysis_manifest:str="",dataset_id:str="",
           operation:Literal["detect","initialize","update","automatic","point"]="detect",
           state_path:str="")->InferenceResult:
    """Use native project registry and discovered tools. Never pass the benchmark identity."""
    if dataset_id or bool(image_before)!=bool(image_after) or bool(image_before)==bool(analysis_manifest):
        raise ValueError("Supply either a public benchmark pair or a public benchmark manifest. No dataset name.")
    manifest=None;path=None;profile=None
    if analysis_manifest:
        path=local_path(analysis_manifest)
        manifest=json.loads(path.read_text(encoding="utf-8-sig"))
        evidence=[{"path":str(path),"sha256":digest(path)}]
    else:
        profile=profile_pair(image_before,image_after,check_alignment=False)
        evidence=[{"path":profile[k]["path"],"sha256":profile[k]["sha256"]} for k in ("before","after")]
    if state_path:state_path=str(local_path(state_path))
    result=select_candidates(task_id,available_tools,profile=profile,manifest=manifest,manifest_path=path,
        operation=operation,state_path=state_path,registry=bound_registry())
    result.update(input_evidence=evidence,geometry_verified=False,alignment_check_performed=False,
        registry_manifest_sha256=digest(PUBLISHED/"manifest.json"),
        selection_implementation_sha256=digest(S/"agent_framework/tool_selection.py"))
    # Test scores are not execution evidence or input to the planner.
    for entry in result["candidates"]:entry.pop("evaluations",None)
    return save("tool_selection",output_dir,result)
if __name__=="__main__":app.run(transport="stdio")
