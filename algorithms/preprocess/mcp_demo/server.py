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
sys.path.insert(0, str(MODULE.parent))
from registered_coverage import require_full_registration_coverage

from typing import Literal
from uuid import uuid4
import numpy as np
from PIL import Image
from inference import histogram_match, denoise, deblur

mcp = FastMCP("preprocess")


def rgb(path):
    with Image.open(path) as image:
        image.load()
        require_full_registration_coverage(path, image)
        if image.mode != "RGB" or image.format not in {"PNG","JPEG"} or "transparency" in image.info:
            raise ValueError("Provide a fully valid 8-bit RGB PNG or JPEG")
        return np.array(image)


def save(image, folder):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid4().hex}.png"
    Image.fromarray(image).save(path)
    return {"image": str(path), "width": image.shape[1], "height": image.shape[0]}


@mcp.tool()
def repair_match(reference: AbsolutePath, source: AbsolutePath, output_dir: AbsolutePath) -> dict[str, Any]:
    """Match source RGB histogram to reference; writes a new RGB PNG under output_dir."""
    return save(histogram_match(rgb(reference), rgb(source)), output_dir)


@mcp.tool()
def repair_denoise(image: AbsolutePath, output_dir: AbsolutePath,
                   method: Literal["nlmeans","bilateral","median","gaussian"]="nlmeans",
                   ksize: int=5, h: float=10, d: int=9, sigma_color: float=75,
                   sigma_space: float=75) -> dict[str, Any]:
    """Denoise fully valid RGB. ksize for median/gaussian, h for nlmeans, d/sigmas for bilateral."""
    if not (1 <= ksize <= 31 and ksize%2 and 1 <= d <= 31 and 0 <= h <= 255
            and 0 < sigma_color <= 255 and 0 < sigma_space <= 255):
        raise ValueError("Use odd ksize 1..31, d 1..31, h 0..255, sigmas (0,255]")
    return save(denoise(rgb(image),method,ksize=ksize,h=h,d=d,sigma_color=sigma_color,
                        sigma_space=sigma_space),output_dir)


@mcp.tool()
def repair_sharpen(image: AbsolutePath, output_dir: AbsolutePath, amount: float=1.5,
                   sigma: float=1.0) -> dict[str, Any]:
    """Apply unsharp masking to fully valid RGB. Writes new PNG; sharpening proxy for blur."""
    if not (0 <= amount <= 10 and 0 < sigma <= 32):
        raise ValueError("Use amount in [0,10] and sigma in (0,32]")
    return save(deblur(rgb(image),amount=amount,sigma=sigma),output_dir)


if __name__ == "__main__":
    mcp.run(transport="stdio")
