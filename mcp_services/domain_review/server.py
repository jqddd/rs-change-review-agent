"""MCP interface for dataset evidence and pixel-mask review."""
import json
from pathlib import Path
import sys
import time
from uuid import uuid4
from typing import Literal

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from mcp_services.common import InferenceResult, absolute_path
from agent_framework.domain_registry import BUILDING, evidence_rows, load_registry, route_building
from agent_framework.tool_selection import select_candidates
from algorithms.domain_review import assess_mask, compare_masks, local_path, match_datasets, profile_pair, read_mask, score_semantic
from algorithms.multidomain_common import write_raster
from affine import Affine
from rasterio.crs import CRS
from PIL import Image
import numpy as np

mcp = FastMCP("rs_domain_review")
ANNOTATIONS = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)


def save(operation, output_dir, findings, extra=None, started=None):
    run_id = operation + "_" + uuid4().hex
    directory = absolute_path(output_dir, "output_dir") / run_id
    directory.mkdir(parents=True, exist_ok=False)
    artifacts = extra(directory) if extra else []
    path = directory / "result.json"
    artifacts.append({"kind": "run_record", "path": str(path)})
    result = InferenceResult(run_id=run_id, summary=operation, artifacts=artifacts,
                             diagnostics=findings, warnings=[],
                             provenance={"algorithm": operation, "scope": "domain review"},
                             elapsed_seconds=time.perf_counter()-started if started is not None else 0)
    path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return result


def load_profile(path):
    document = json.loads(local_path(path).read_text(encoding="utf-8"))
    if document.get("summary") != "image_profile":
        raise ValueError("Expected the result.json from rs_analyze_image_pair")
    return document["diagnostics"]


@mcp.tool(name="rs_analyze_image_pair", annotations=ANNOTATIONS)
def analyze(image_before: str, image_after: str, output_dir: str) -> InferenceResult:
    """Profile two existing PNG/JPEG or GeoTIFF paths. Inspects translation on RGB256 and preserves unknown metadata."""
    started = time.perf_counter()
    return save("image_profile", output_dir, profile_pair(image_before, image_after), started=started)


@mcp.tool(name="rs_search_dataset", annotations=ANNOTATIONS)
def search_dataset(query: str, output_dir: str, task_id: str = "") -> InferenceResult:
    """Search the local dataset registry by name/id and optionally task ID such as T01."""
    rows = load_registry()["datasets"].values()
    rows = [row for row in rows if (not task_id or task_id in row["tasks"])
            and query.casefold() in (row["id"]+" "+row["name"]).casefold()]
    return save("dataset_search", output_dir, {"matches": len(rows), "datasets": rows[:12]})


@mcp.tool(name="rs_match_dataset", annotations=ANNOTATIONS)
def match(profile_path: str, task_id: str, output_dir: str, top_k: int = 3) -> InferenceResult:
    """Compare image statistics with compatible reference datasets. Distance is descriptive and never confirms dataset identity."""
    if not 1 <= top_k <= 10:
        raise ValueError("top_k must be in 1..10")
    path = ROOT / "configs/agent/domain-references.json"
    references = json.loads(path.read_text(encoding="utf-8"))["references"] if path.is_file() else []
    return save("dataset_match", output_dir, match_datasets(load_profile(profile_path), references, task_id, top_k))


@mcp.tool(name="rs_search_model", annotations=ANNOTATIONS)
def search_model(query: str, output_dir: str, task_id: str = "") -> InferenceResult:
    """Search model/checkpoint records, operational status and exact-weight evaluation evidence by name, ID or tool."""
    rows = load_registry()["models"].values()
    rows = [row for row in rows if (not task_id or task_id in row["task_ids"])
            and query.casefold() in " ".join(str(row.get(key) or "") for key in
                ("algorithm", "dataset_name", "model_id", "checkpoint_id", "tool_id")).casefold()]
    keys = ("model_id", "tool_id", "service", "local_checkpoint_sha256", "algorithm", "dataset_id",
            "checkpoint", "trained_on", "evaluated_on", "local_evaluations", "status", "integration_state", "native_size",
            "input", "output_contract", "license", "evidence_urls", "operational_status", "canonical_model_id",
            "checkpoint_id", "checkpoint_files", "tool_ids", "runtime", "known_limits", "unknown_fields", "inference_cost")
    return save("model_search", output_dir, {"matches": len(rows), "models": [
        {key: row.get(key) for key in keys} for row in rows[:10]]})


@mcp.tool(name="rs_select_change_tools", annotations=ANNOTATIONS)
def select_tools(task_id: str, available_tools: list[str], output_dir: str,
                 image_before: str = "", image_after: str = "", analysis_manifest: str = "",
                 profile_path: str = "", dataset_id: str = "",
                 operation: Literal["detect", "initialize", "update", "automatic", "point"] = "detect",
                 state_path: str = "") -> InferenceResult:
    """Filter registered change tools for T01–T18 using existing RGB inputs or a task-specific manifest. Pass tool names from current MCP discovery. Returns compatible candidates, missing fields, blocked tools and scoped evaluation citations. Checks local weights and input headers, loads no model. Full tool validation remains required. Test scores do not establish a best-model ranking. T07 update requires state_path; T18 point requires a manifest point."""
    started = time.perf_counter()
    from agent_framework.domain_registry import digest, PUBLISHED
    if sum((bool(image_before or image_after), bool(analysis_manifest), bool(profile_path))) > 1:
        raise ValueError("Provide RGB paths, an analysis_manifest, or an existing profile_path")
    profile, manifest, manifest_path = None, None, None
    if profile_path:
        profile = load_profile(profile_path)
        for phase in ("before", "after"):
            if digest(local_path(profile[phase]["path"])) != profile[phase]["sha256"]:
                raise ValueError("Input image changed since profiling; generate a new profile")
    elif image_before and image_after:
        profile = profile_pair(image_before, image_after)
    elif analysis_manifest:
        manifest_path = local_path(analysis_manifest)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("analysis_manifest must contain a JSON object")
    if state_path:
        state_path = str(local_path(state_path))
    result = select_candidates(task_id, available_tools, profile=profile, manifest=manifest,
                               manifest_path=manifest_path, dataset_id=dataset_id,
                               operation=operation, state_path=state_path)
    result["registry_manifest_sha256"] = digest(PUBLISHED / "manifest.json")
    result["selection_implementation_sha256"] = digest(ROOT / "agent_framework/tool_selection.py")
    result["input_evidence"] = ([{"path": str(manifest_path), "sha256": digest(manifest_path)}] if manifest_path else
                                [{"path": profile[phase]["path"], "sha256": profile[phase]["sha256"]}
                                 for phase in ("before", "after")] if profile else [])
    if bool(image_before) != bool(image_after):
        result["input_missing"] = ["image_after" if image_before else "image_before"]
    return save("tool_selection", output_dir, result, started=started)


@mcp.tool(name="rs_route_building_change", annotations=ANNOTATIONS)
def route(profile_path: str, available_tools: list[str], output_dir: str,
          dataset_id: str = "", allow_trial: bool = False, reference_evidence_path: str = "") -> InferenceResult:
    """Route a building-change task using the actual image profile, discovered tools and exact-checkpoint local evaluation evidence."""
    reference = None
    if reference_evidence_path:
        reference = json.loads(local_path(reference_evidence_path).read_text(encoding="utf-8"))["entries"]
    result = route_building(load_profile(profile_path), dataset_id or None, available_tools, allow_trial, evidence=reference)
    if reference_evidence_path:
        result["reference_evidence_path"] = str(local_path(reference_evidence_path))
        from agent_framework.domain_registry import digest
        result["reference_evidence_sha256"] = digest(local_path(reference_evidence_path))
        result["deployment_scope"] = "Caller-selected experimental references"
    return save("building_route", output_dir, result)


@mcp.tool(name="rs_evaluate_result", annotations=ANNOTATIONS)
def evaluate(prediction_path: str, reference_image: str, output_dir: str) -> InferenceResult:
    """Check a binary PNG/GeoTIFF label mask (0/1/255 ignore) against the reference image grid and flag degenerate results."""
    started = time.perf_counter()
    mask, valid, grid = read_mask(prediction_path, ignore=255)
    reference = local_path(reference_image)
    if reference.suffix.lower() in (".tif", ".tiff"):
        import rasterio
        with rasterio.open(reference) as dataset:
            shape = (dataset.height, dataset.width)
            expected = (str(dataset.crs), tuple(dataset.transform))
    else:
        with Image.open(reference) as image:
            shape, expected = (image.height, image.width), None
    if mask.shape != shape or grid != expected:
        raise ValueError("Mask and reference image grids differ")
    return save("mask_review", output_dir, assess_mask(mask, valid), started=started)


@mcp.tool(name="rs_compare_predictions", annotations=ANNOTATIONS)
def compare(first_mask: str, second_mask: str, output_dir: str) -> InferenceResult:
    """Compare two binary 0/1 masks of the same task and grid. 255 is invalid. Produce a disagreement mask."""
    started = time.perf_counter()
    diagnostics, difference, valid, grid = compare_masks(first_mask, second_mask)
    labels = np.where(valid, difference, 255).astype(np.uint8)

    def output(directory):
        if grid:
            reference = {"height": labels.shape[0], "width": labels.shape[1],
                         "crs": CRS.from_string(grid[0]), "transform": Affine(*grid[1][:6])}
            return [write_raster(directory, "disagreement", labels, reference, 255)]
        path = directory / "disagreement.png"
        Image.fromarray(labels).save(path)
        return [{"kind": "disagreement", "path": str(path), "labels": {"0": "agree", "1": "differ", "255": "invalid"}}]

    return save("mask_comparison", output_dir, diagnostics, output, started)


@mcp.tool(name="rs_score_label_masks", annotations=ANNOTATIONS)
def score(prediction_path: str, ground_truth_path: str, class_ids: list[int],
          output_dir: str, ignore_id: int = 255) -> InferenceResult:
    """Score same-taxonomy semantic or binary pixel labels on identical grids and shared valid pixels. Pass explicit class IDs and ignore label."""
    started = time.perf_counter()
    result = score_semantic(prediction_path, ground_truth_path, class_ids, ignore_id)
    return save("label_scores", output_dir, result, started=started)


@mcp.resource("rs://capabilities/domain_review")
def capabilities() -> str:
    return json.dumps({"schema_version": "0.1", "scope": "profiling, registry search, reference matching and review",
                       "tool_name": "rs_select_change_tools", "selection_tasks": [f"T{i:02d}" for i in range(1, 19)],
                       "routing_task": "building_change", "candidate_tools": list(BUILDING),
                       "measured_evidence_records": len(evidence_rows()), "reports_calibrated_confidence": False})


if __name__ == "__main__":
    mcp.run(transport="stdio")
