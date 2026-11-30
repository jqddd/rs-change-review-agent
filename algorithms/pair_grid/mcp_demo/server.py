"""Local stdio tools. All paths are on the server host."""
from pathlib import Path
import sys

from mcp.server.fastmcp import FastMCP
from typing import Annotated, Any
from pydantic import AfterValidator


def absolute(path: Path) -> Path:
    if not path.is_absolute():
        raise ValueError("Supply an absolute path on the server host")
    return path


AbsolutePath = Annotated[Path, AfterValidator(absolute)]

MODULE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE))

import os
import subprocess
from pair_grid import inspect_pair, tile_pair, restore_mask

mcp = FastMCP("pair_grid")


@mcp.tool()
def grid_inspect(before: AbsolutePath, after: AbsolutePath) -> dict[str, Any]:
    """Read both RGB raster headers; compare grid metadata. No content-registration test."""
    return inspect_pair(before, after)


@mcp.tool()
def grid_tile(before: AbsolutePath, after: AbsolutePath, out: AbsolutePath,
              size: int = 256, pixel_aligned: bool = False) -> dict[str, Any]:
    """Tile uint8 RGB pairs onto T1 grid. Confirm alignment for PNG. out must be new."""
    if not 1 <= size <= 4096:
        raise ValueError("Choose a tile size between 1 and 4096")
    return {"manifest": str(tile_pair(before, after, out, size, pixel_aligned))}


@mcp.tool()
def grid_predict_tiles(manifest: AbsolutePath, out: AbsolutePath) -> dict[str, Any]:
    """Run TinyCD on full valid 256x256 batch tiles; skipped tiles get 255. New out directory."""
    env = os.environ
    if not all(env.get(k) for k in ("TINYCD_PYTHON", "TINYCD_DIR")):
        raise ValueError("Configure TINYCD_PYTHON and TINYCD_DIR on the server")
    subprocess.run([env["TINYCD_PYTHON"], MODULE/"handoff.py", manifest, out,
                    env["TINYCD_DIR"]], check=True, stdin=subprocess.DEVNULL, capture_output=True, timeout=300)
    return {"predictions": str(out), "coverage": str(out/"coverage.json")}


@mcp.tool()
def grid_restore(manifest: AbsolutePath, predictions: AbsolutePath, out: AbsolutePath) -> dict[str, Any]:
    """Restore batch-bound PNG predictions into a new T1-grid GeoTIFF; NoData=255."""
    restore_mask(manifest, [(p.stem,p) for p in predictions.glob("*.png")], out)
    return {"mask": str(out)}


if __name__ == "__main__":
    mcp.run(transport="stdio")
