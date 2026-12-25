"""Native-grid candidate selection for authorized, already aligned inputs."""

import json
import os
from pathlib import Path
import sys
from typing import Literal

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mcp.server.fastmcp import FastMCP
from agent_framework.domain_registry import PUBLISHED, digest, load_registry
from agent_framework.tool_selection import select_candidates
from algorithms.domain_review import local_path, profile_pair
from mcp_services.common import InferenceResult
from mcp_services.domain_review.server import save


app = FastMCP("rs_cross_scene_selector")


def bound_registry():
    """Relocate published paths only. select_candidates still verifies every checksum."""
    registry = load_registry()
    root = Path(os.environ.get("RS_CHECKPOINT_ROOT", ROOT))
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("RS_CHECKPOINT_ROOT must be an absolute deployment directory")
    root = root.resolve()
    for model in registry["models"].values():
        for checkpoint in model.get("checkpoint_files", []):
            relative = Path(checkpoint["path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Invalid checkpoint registry path")
            path = (root / relative).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Checkpoint outside the configured deployment")
            checkpoint["path"] = str(path)
    return registry


@app.tool(name="rs_analyze_image_pair")
def analyze(image_before: str, image_after: str, output_dir: str) -> InferenceResult:
    """Describe a pair on its original grid without checking or changing alignment."""
    profile = profile_pair(image_before, image_after, check_alignment=False)
    return save("image_profile", output_dir, profile)


@app.tool(name="rs_select_change_tools")
def select(task_id: str, available_tools: list[str], output_dir: str,
           image_before: str = "", image_after: str = "", analysis_manifest: str = "",
           dataset_id: str = "", operation: Literal["detect", "initialize", "update",
                                                     "automatic", "point"] = "detect",
           state_path: str = "") -> InferenceResult:
    """Check input compatibility and registered weights without dataset hints or resampling."""
    if dataset_id or bool(image_before) != bool(image_after) or bool(image_before) == bool(analysis_manifest):
        raise ValueError("Provide a pair or a task manifest without a dataset identity")
    manifest = path = profile = None
    if analysis_manifest:
        path = local_path(analysis_manifest)
        manifest = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(manifest, dict):
            raise ValueError("Expected a manifest object")
        evidence = [{"path": str(path), "sha256": digest(path)}]
    else:
        profile = profile_pair(image_before, image_after, check_alignment=False)
        if profile.get("geospatial_grid_matches") is False:
            raise ValueError("The input grids disagree")
        evidence = [{"path": profile[k]["path"], "sha256": profile[k]["sha256"]}
                    for k in ("before", "after")]
    if state_path:
        state_path = str(local_path(state_path))
    result = select_candidates(task_id, available_tools, profile=profile, manifest=manifest,
                               manifest_path=path, operation=operation, state_path=state_path,
                               registry=bound_registry())
    result.update(input_evidence=evidence, geometry_verified=False, alignment_check_performed=False,
                  rgb_pair_size=profile["before"]["size"] if profile and profile["compatible_rgb_pair"] else None,
                  registry_manifest_sha256=digest(PUBLISHED / "manifest.json"),
                  selection_implementation_sha256=digest(ROOT / "agent_framework/tool_selection.py"))
    for entry in result["candidates"]:
        entry.pop("evaluations", None)
    return save("tool_selection", output_dir, result)


if __name__ == "__main__":
    app.run(transport="stdio")
