"""Local MCP adapter for the team's original quality and registration algorithms."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

from mcp.server.fastmcp import FastMCP
from PIL import Image, PngImagePlugin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from image_quality.inference import ImageQualityInspector
from rigid_evidence import inspect_local_motion, verify as verify_rigid
from registered_coverage import require_full_registration_coverage
from registration.inference import AlignmentInspector, PairRegistrar

mcp = FastMCP("quality_registration")


def absolute(path: Path) -> Path:
    if not path.is_absolute():
        raise ValueError("Provide an absolute server-side path")
    return path


def full_input(path):
    path = absolute(path)
    with Image.open(path) as image:
        require_full_registration_coverage(path, image)
    return path


@mcp.tool()
def quality_inspect(before: Path, after: Path) -> dict[str, Any]:
    """Measure brightness and sharpness clues on fully valid 256x256 RGB PNG/JPEG tiles."""
    return ImageQualityInspector().inspect(str(full_input(before)), str(full_input(after)))


@mcp.tool()
def alignment_inspect(before: Path, after: Path) -> dict[str, Any]:
    """Inspect relative translation on fully valid 256x256 RGB tiles. May return unknown/refused."""
    return AlignmentInspector().inspect(full_input(before), full_input(after))


@mcp.tool()
def alignment_inspect_with_local_motion(before: Path, after: Path) -> dict[str, Any]:
    """Inspect relative translation and measure local motion on aligned or uncertain tiles."""
    result = alignment_inspect(before, after)
    if result["status"] in {"aligned", "unknown"}:
        result["local_motion_check"] = inspect_local_motion(before, after)
    return result


@mcp.tool()
def alignment_verify_rigid(before: Path, after: Path) -> dict[str, Any]:
    """Check uncertain geometry with reciprocal spatial landmarks, without changing either image."""
    return verify_rigid(full_input(before), full_input(after))


@mcp.tool()
def alignment_register(before: Path, after: Path, output_dir: Path) -> dict[str, Any]:
    """Align T2 to T1 by translation. On noop/registered, write derived RGB and 0/1 validity PNGs."""
    absolute(output_dir)
    result = PairRegistrar().register(full_input(before), full_input(after))
    image = result.pop("aligned_image")
    valid = result.pop("valid_mask")
    result.update(aligned_image=None, valid_mask=None)
    if image is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        final = output_dir / uuid4().hex
        with TemporaryDirectory(dir=output_dir) as tmp:
            stage = Path(tmp) / "result"
            stage.mkdir()
            metadata = PngImagePlugin.PngInfo()
            covered = int(valid.sum())
            result["coverage"] = {"valid_pixels": covered, "total_pixels": int(valid.size),
                                  "fully_valid": covered == valid.size}
            if covered != valid.size:
                metadata.add_text("scene_c_nodata_mask", "valid.png")
            Image.fromarray(image).save(stage / "aligned.png", pnginfo=metadata)
            Image.fromarray(valid).save(stage / "valid.png")
            stage.rename(final)
        result.update(aligned_image=str(final / "aligned.png"), valid_mask=str(final / "valid.png"))
    return result


if __name__ == "__main__":
    mcp.run(transport="stdio")
