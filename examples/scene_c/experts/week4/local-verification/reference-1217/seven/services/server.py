"""Local stdio MCP for four pinned Scene C detector backends."""

from contextlib import redirect_stdout
from functools import cache
from hashlib import file_digest, sha256
import os
from pathlib import Path
import sys

from mcp.server.fastmcp import FastMCP
from PIL import Image


ROOT = Path(__file__).resolve().parents[5]
PROTOCOL = ROOT / "week4/数据域匹配1215/dev/D/seven/adapters.py"
PROTOCOL_SHA256 = "996c7c43301ffa5436fa8991e7603a2362aee5bb0feb324dad7b7cbc1a3d4c93"
EXPERTS = {
    "schanger_plus": ("X02", "levirplus"),
    "bandon_tinycd": ("B05", "bandon"),
    "gz_dminet": ("GZ", "gz"),
    "mci": ("R031", "levir-mci"),
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def protocols():
    source = PROTOCOL.read_bytes()
    if sha256(source).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("Detector adapter SHA-256 mismatch")
    namespace = {"__file__": str(PROTOCOL), "__name__": "pinned_scene_experts"}
    exec(compile(source, str(PROTOCOL), "exec"), namespace)
    return namespace


def local_path(value):
    path = Path(value)
    if not path.is_absolute() or path.drive.startswith("\\\\"):
        raise ValueError("Expected an absolute local path")
    return path.resolve(strict=True)


def checked_rgb(value):
    path = local_path(value)
    with Image.open(path) as image:
        if (image.size != (256, 256) or image.mode != "RGB" or getattr(image, "n_frames", 1) != 1
                or "transparency" in image.info or image.getexif().get(274, 1) != 1):
            raise ValueError("Expected one native, opaque, 256×256 RGB tile without an orientation tag")
        image.load()
    return path


def serve(alias):
    backend, _ = EXPERTS[alias]
    adapter = protocols()
    weight_path, weight_sha = adapter["PATHS"][backend]
    weight = local_path(os.environ["SCENE_EXPERT_WEIGHTS"])
    if weight != (ROOT / weight_path).resolve(strict=True) or digest(weight) != weight_sha:
        raise ValueError("Detector checkpoint does not match the pinned deployment")

    mcp = FastMCP(alias)

    @cache
    def model():
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        predict, foreground, _ = adapter["load"](backend, torch)
        return torch, predict, foreground

    @mcp.tool(name=f"{alias}_detect_building_change")
    def detect(image_before: str, image_after: str) -> dict:
        """Infer building change from two aligned 256×256 RGB tiles."""
        before, after = checked_rgb(image_before), checked_rgb(image_after)
        output = local_path(os.environ["SCENE_EXPERT_OUTPUT"])
        if not output.is_dir() or any(output.iterdir()):
            raise ValueError("Detector output must be a dedicated empty directory")
        # Keep third-party import and inference logs off the stdio protocol stream.
        with redirect_stdout(sys.stderr):
            torch, predict, foreground = model()
            with torch.inference_mode():
                mask = (predict(before, after) == foreground).astype("uint8")
        path = output / "mask.png"
        with path.open("xb") as stream:
            Image.fromarray(mask).save(stream, format="PNG")
        return {"mask_path": str(path), "changed_pixels": int(mask.sum()), "weight_sha256": weight_sha}

    mcp.run(transport="stdio")


if __name__ == "__main__":
    serve(sys._xoptions["scene_expert"])
