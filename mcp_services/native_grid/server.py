"""Read-only MCP adapter for the independently pinned native product index."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from native_grid import NativeGridIndex

mcp = FastMCP("native_grid")


def input_fingerprints(before, after):
    inputs = {}
    for key, path in (("before", before), ("after", after)):
        with path.open("rb") as stream:
            inputs[key] = {"path": str(path), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
    return inputs


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def native_grid_verify(before: Path, after: Path) -> dict[str, Any]:
    """Verify ordered imagery against a pinned published RGB product and native crop window.

    Input paths are absolute. The result does not certify pixel alignment or estimate changes.
    """
    if not before.is_absolute() or not after.is_absolute():
        raise ValueError("Use absolute server-side image paths")
    try:
        inputs = input_fingerprints(before, after)
        expected = os.environ.get("RS_NATIVE_GRID_EXPECTED")
        index = NativeGridIndex(os.environ["RS_NATIVE_GRID_INDEX"], os.environ["RS_NATIVE_GRID_SHA256"],
                                parent_cache=os.environ.get("RS_NATIVE_GRID_PARENT_CACHE"))
        try:
            # Paths from the user only select input imagery. The deployment sets the trust roots.
            result = index.lookup(before, after, expected=json.loads(expected) if expected else None)
        finally:
            index.close()
        if inputs != input_fingerprints(before, after):
            return dict(status="conflict", reason="encoded_input_changed_during_verification")
        if result["status"] == "verified":
            return dict(result, mode="native_product_reference_grid", inputs=inputs)
        return result
    except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
        return dict(status="conflict", reason="native_grid_verifier_failed", detail=str(exc))


if __name__ == "__main__":
    mcp.run(transport="stdio")
