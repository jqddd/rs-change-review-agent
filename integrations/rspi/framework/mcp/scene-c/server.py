"""RSPi annotations and pixel units for the pinned Scene C web service."""
import asyncio
import json
import os
from pathlib import Path
import sys

from mcp import types
from mcp.server.stdio import stdio_server

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prepare import source_root, asset_paths


def annotate(server, *, backends):
    handlers = server.request_handlers
    original_list = handlers[types.ListToolsRequest]
    original_call = handlers[types.CallToolRequest]

    async def list_tools(request):
        response = await original_list(request)
        for tool in response.root.tools:
            tool.annotations = types.ToolAnnotations(readOnlyHint=False, destructiveHint=True,
                                                     openWorldHint=False)
            tool.description = "Building change, native 256x256 RGB PNG pair, pixel units. " + tool.description
            if tool.name == "detect":
                properties = tool.inputSchema["properties"]
                backend = properties["backend"]
                tool.inputSchema["properties"] = {**properties, "backend": {
                    **backend, "enum": [name for name in backend["enum"] if name in backends]}}
        return response

    async def call_tool(request):
        response = await original_call(request)
        result = response.root
        if request.params.name == "start" and result.isError:
            # Upstream masks validation errors. Only rescan weights on failure.
            try:
                asset_paths(include_whu="tinycd_whu" in backends)
            except ValueError as error:
                result.structuredContent = {"outcome": "technical_failure", "reason": str(error)}
        if result.structuredContent is not None:
            result.structuredContent.update(coordinate_frame="pixel", units={
                "area": "pixel", "regions": "count", "coverage": "pixel"})
            result.content = [types.TextContent(type="text", text=json.dumps(result.structuredContent))]
        return response

    handlers[types.ListToolsRequest] = list_tools
    handlers[types.CallToolRequest] = call_tool
    return server


def checked_backends(config, weights):
    from scripts.scene_c_prepare import _approved_json

    # The tool schema covers every approved job. inspect still limits each pair.
    entries = list(config["approved_jobs"])
    if config.get("screening_deployment") is not None:
        entries.append(config["screening_deployment"])
    names = set()
    for entry in entries:
        record = _approved_json(Path(entry["path"]), entry["sha256"], "approved backend configuration")
        for name, spec in record["backends"].items():
            file = Path(spec["checkpoint"])
            if not file.is_file() or not file.resolve().is_relative_to(weights):
                raise ValueError(f"Missing or misplaced {file.name}. See mcp/scene-c/weights/README.md")
            names.add(name)
    return names


async def serve():
    source_root()
    from mcp_services.scene_c.server import WebJobs, _preload_native_dependencies, create_server
    from scripts.scene_c_prepare import _approved_json

    path = Path(os.environ["SCENE_WEB_CONFIG"])
    pin = os.environ["SCENE_WEB_SHA256"]
    config = _approved_json(path, pin, "web config")
    jobs = WebJobs(path, pin)
    manifest = _approved_json(Path(config["references"]["root"]) / "features/manifest.json",
                              config["references"]["feature_manifest_sha256"], "feature manifest")
    weights = Path(os.environ.get("RSPI_MCP_WEIGHTS_DIR", HERE / "weights")).resolve()
    dino = Path(os.environ.get("SCENE_DINO_DIR", weights / "dinov2-small")).resolve()
    backends = checked_backends(config, weights)
    for key in ("weights", "model_config"):
        file = Path(manifest[key])
        if not file.is_file() or file.resolve().parent != dino:
            raise ValueError(f"Missing or misplaced {file.name}. See mcp/scene-c/weights/README.md")
    # Native imports after the stdio reader starts can block on Windows.
    _preload_native_dependencies()
    server = annotate(create_server(web_jobs=jobs), backends=backends)
    try:
        async with stdio_server() as (receive, send):
            await server.run(receive, send, server.create_initialization_options())
    finally:
        await jobs.close()


if __name__ == "__main__":
    try:
        asyncio.run(serve())
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"Scene C configuration error: {error}")
