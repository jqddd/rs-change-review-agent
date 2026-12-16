"""Expose the approved single-job Scene C session over local MCP stdio."""

import argparse
import asyncio
from importlib import import_module
import json
import os
from pathlib import Path
import sys

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import CallToolResult, TextContent, Tool

from agent_framework.scene_detector import _TOOLS as DETECTORS
from agent_framework.scene_runtime import open_job


_DESCRIPTIONS = {
    "inspect": "Inspect the bound inputs and usable support at the start of an open attempt. A successful inspection records input and support evidence.",
    "geometry": "Assess geometric evidence for the bound target after a successful inspect. A successful result establishes eligibility and lists available backends.",
    "detect": "After geometry, choose one of its eligible backends using task priority, features and reference metrics when provided. Without accuracy evidence do not claim optimality. Create one candidate mask.",
    "review": "Review a detected candidate without changing its mask. Review and statistics may run in either order. If statistics have already succeeded, an accepted review can complete delivery.",
    "statistics": "Measure building change pixels and regions on the supported part of a detected candidate using valid statistics questions. Review and statistics may run in either order. If review has already succeeded, successful statistics can complete delivery.",
    "diagnose": "Immediately end the open attempt with a diagnosis and abandon all remaining work, including detection. Calling this tool to check status also ends the attempt.",
}
_PROPERTIES = {
    "detect": {"backend": {"type": "string", "enum": sorted(DETECTORS)}},
    "statistics": {"questions": {
        "type": ["object", "null"],
        "description": "Building statistics questions with the requested pixel and region measures in either order.",
    }},
}
_OUTCOMES = {"incomplete", "strict_full", "strict_partial", "estimate", "authorized_estimate",
             "diagnosis", "technical_failure"}
_REASONS = {
    "inputs_inspected", "target_eligible", "candidate_detected", "mask_reviewed", "mask_measured",
    "statistics_measured", "statistics_recorded", "statistics_ready", "delivered", "attempt_finished",
    "diagnosis_requested",
    "unknown_action", "invalid_action_parameters", "step_out_of_order", "backend_unavailable",
    "statistics_questions_required", "unsupported_statistics_questions", "step_failed",
    "source_registration_missing", "source_registration_mismatch", "source_conflict", "source_pair_mismatch",
    "not_temporal_pair", "source_not_verified", "unregistered_raster_sidecar", "input_sha_mismatch",
    "ambiguous_source_frames", "ambiguous_source_orientation", "unsupported_source_format",
    "grid_metadata_disagree", "invalid_target", "target_out_of_bounds", "requires_rgb256_target", "requires_rgb8_source",
    "quality_unusable_or_unknown", "insufficient_texture", "suspected_sharpness_loss",
    "no_supported_target_pixels", "explicit_support_unverified", "geometry_unknown", "grid_unverified",
    "geometry_conflict", "geometry_mismatch", "geometry_misaligned", "incomplete_target_support",
    "no_same_domain_backend", "no_adaptive_backend", "no_unique_fixed_backend", "mask_review_rejected",
}
_PIXEL_FIELDS = ("changed_pixels", "valid_pixels", "region_count", "region_min_pixels",
                 "small_region_count", "small_region_pixels")


def _visible(reply):
    result = {}
    for field, allowed in (
        ("outcome", _OUTCOMES), ("reason", _REASONS), ("quality", {"normal", "risk", "unusable"}),
        ("delivery_kind", {"strict_full", "strict_partial", "estimate", "authorized_estimate"}),
        ("backend", DETECTORS),
    ):
        value = reply.get(field)
        if isinstance(value, str) and value in allowed:
            result[field] = value
    if "outcome" not in result:
        raise ValueError("Invalid business reply")
    result.setdefault("reason", "not_available")
    if result["outcome"] == "diagnosis":
        diagnosis = dict(outcome="diagnosis", reason=result["reason"], public_delivery=False, report_covered_pixels=0)
        target, valid = reply.get("target_pixels"), reply.get("input_valid_pixels")
        if type(target) is int and 0 <= target < 10**15:
            diagnosis["target_pixels"] = target
            if type(valid) is int and 0 <= valid <= target:
                diagnosis["input_valid_pixels"] = valid
        return diagnosis
    for field in _PIXEL_FIELDS:
        value = reply.get(field)
        if type(value) is int and 0 <= value < 10**15:
            result[field] = value
    coverage = reply.get("coverage")
    if type(coverage) in (int, float) and 0 <= coverage < 10**15:
        result["coverage"] = coverage
    if isinstance(reply.get("public_delivery"), bool):
        result["public_delivery"] = reply["public_delivery"]
    if reply.get("public_delivery") is True and isinstance(reply.get("same_domain"), bool):
        result["same_domain"] = reply["same_domain"]
    backends = reply.get("backends")
    if isinstance(backends, list):
        result["backends"] = [item for item in backends if isinstance(item, str) and item in DETECTORS]
        if result["reason"] == "target_eligible" and "candidates" in reply:
            result["features"] = {
                role: {key: value for key, value in reply["features"][role].items()
                       if key in {"brightness", "contrast", "entropy", "texture"}
                       and type(value) in (int, float) and 0 <= value <= 1}
                for role in ("before", "after")
            }
            result["candidates"] = {}
            for name in result["backends"]:
                item = reply["candidates"][name]
                references = []
                for ref in item["reference"]:
                    metrics = ref.get("metrics") or {}
                    references.append({k: v for k, v in dict(metrics, sample_count=ref.get("sample_count")).items()
                                       if k in {"f1", "precision", "recall", "sample_count"}
                                       and type(v) in (int, float)})
                result["candidates"][name] = {"same_domain": item["same_domain"] is True, "reference": references}
    return result


def _result(record, *, error=False):
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(record, ensure_ascii=True))],
        structuredContent=record,
        isError=error,
    )


def _error(reason):
    return _result({"outcome": "technical_failure", "reason": reason}, error=True)


def create_server(session):
    server = Server("scene_c")

    @server.list_tools()
    async def list_tools():
        return [
            Tool(name=action, description=description, inputSchema={
                "type": "object",
                "properties": _PROPERTIES.get(action, {}),
                "required": ["backend"] if action == "detect" else [],
                "additionalProperties": False,
            })
            for action, description in _DESCRIPTIONS.items()
        ]

    @server.call_tool(validate_input=False)
    async def call_tool(action, arguments):
        # Keep SDK validation errors and private backend exceptions out of tool results.
        if action not in _DESCRIPTIONS:
            return _error("unknown_action")
        if not isinstance(arguments, dict) or arguments.keys() - _PROPERTIES.get(action, {}):
            return _error("invalid_action_parameters")
        try:
            reply = await session.act(action, **arguments)
            return _result(_visible(reply))
        except Exception:
            return _error("tool_error")

    return server


def _preload_native_dependencies():
    # Resolve the lazy exports used by M1, M6 and M7 before Windows stdio starts.
    import_module("agent_framework.scene_probe")
    for module, names in (
        ("scipy.ndimage", ("distance_transform_edt",)),
        ("skimage.measure", ("label", "regionprops")),
        ("algorithms.change_statistics.spatial", ("locate",)),
        ("rasterio.features", ("geometry_mask",)),
        ("rasterio.io", ("MemoryFile",)),
    ):
        dependency = import_module(module)
        for name in names:
            getattr(dependency, name)


async def _serve(job, expected_sha256):
    async with open_job(job, expected_sha256) as session:
        _preload_native_dependencies()
        server = create_server(session)
        async with stdio_server() as (receive, send):
            await server.run(receive, send, server.create_initialization_options())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    os.environ.pop("DEEPSEEK_API_KEY", None)
    try:
        asyncio.run(_serve(args.job, args.sha256))
    except Exception:
        print("Scene C MCP stopped during startup or transport", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
