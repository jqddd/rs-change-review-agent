"""Read-only supplementary image-quality observation for the original image pair."""
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from measure import measure_tile

mcp = FastMCP("tile_clarity")


@mcp.tool()
def clarity_inspect(before: Path, after: Path) -> dict[str, Any]:
    """Measure no-reference blur in four quadrants of each image, without modifying the inputs."""
    return dict(method="crete_blur_effect_11", threshold=0.35, minimum_span=16,
                images={key: measure_tile(path) for key, path in (("before", before), ("after", after))})


if __name__ == "__main__":
    mcp.run()
