"""Scene C private M3 verifier. Never warp pixels or authorize a delivery here."""
import sys
from math import hypot, isfinite
from pathlib import Path

import cv2
import numpy as np
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Re-export the original primitives for reproducible v2 offline comparisons.
from algorithms.registration.landmarks import VERSION, _phase, phase_evidence, rigid_evidence
from algorithms.registration.structural import gray, inspect_phase, inspect_rigid
from algorithms.registration.target import load_rgb
from agent_framework.m3_policy import ESTIMATE_LIMIT

mcp = FastMCP("rs_scene_geometry_mcp")
READ = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)


def _native(raw: str, side: int) -> tuple[np.ndarray, dict]:
    path = Path(raw)
    if not path.is_absolute() or path.drive.startswith("\\\\"):
        raise ValueError("Provide an absolute local image path")
    path = path.resolve(strict=True)
    if path.drive.startswith("\\\\") or not path.is_file() or path.stat().st_size > 4194304:
        raise ValueError("Expected a local RGB image up to 4 MiB")
    image, digest = load_rgb(path)
    if image.shape != (side, side, 3):
        raise ValueError(f"Provide a native, upright, opaque {side}x{side} RGB target from M1")
    return image, dict(path=str(path), sha256=digest, shape=[side, side, 3])


def _read(raw: str) -> tuple[np.ndarray, dict]:
    image, binding = _native(raw, 256)
    return gray(image), binding


@mcp.tool(annotations=READ)
def alignment_probe_structure(before: str, after: str, mode: str = "local") -> dict:
    """Advisory structure check. Input native RGB256 or a genuine centred RGB512 crop for context."""
    from algorithms.registration.m3_screen import probe
    from algorithms.registration.m3_region import region_votes
    if mode not in ("local", "context"):
        raise ValueError("Unsupported probe")
    side = 512 if mode == "context" else 256
    a, first = _native(before, side)
    b, second = _native(after, side)
    evidence = probe(a, b, mode=mode)
    if mode == "context":
        a, b = a[128:384, 128:384], b[128:384, 128:384]
    return dict(status="unknown", reason="screening_evidence_only",
                inputs=dict(before=first, after=second), votes=region_votes(a, b), **evidence)


@mcp.tool(annotations=READ)
def alignment_check_residual(before: str, after: str) -> dict:
    """Measure a coherent cluster of residual motion on the selected target. Veto evidence only."""
    from algorithms.registration.local_flow import residual_flow
    from algorithms.registration.m3_patch import patch_motion
    a, first = _native(before, 256)
    b, second = _native(after, 256)
    return dict(status="unknown", reason="screening_evidence_only", method="bidirectional_lk_v1",
                patch_method="reciprocal_18px_v1", inputs=dict(before=first, after=second),
                **residual_flow(a, b), **patch_motion(a, b))


@mcp.tool(annotations=READ)
def alignment_inspect_with_local_motion(before: str, after: str) -> dict:
    """Check global and local phase displacement on two absolute RGB256 paths, T1 then T2. A veto only."""
    a, first = _read(before)
    b, second = _read(after)
    return dict(input_metadata=dict(image_before=first, image_after=second), **inspect_phase(a, b))


def rigid_may_use_grid(rigid: dict) -> bool:
    """Only omit a grid when rigid observations alone preclude its use under graded_v2."""
    if rigid["status"] != "unknown":
        return False
    if rigid.get("implementation") != "scene_m3_structure_3":
        return True
    if (rigid.get("reason") not in ("insufficient_reciprocal_landmarks", "insufficient_spatial_coverage")
            or rigid.get("local_motion_check", {}).get("status") == "conflict"):
        return False
    votes = list(rigid["anchors"]) + list(rigid.get("corner_check", {}).get("anchors", []))
    if not all(type(p[k]) in (int, float) and isfinite(p[k]) for p in votes for k in ("dx", "dy")):
        raise ValueError("Invalid rigid observation")
    return not any(hypot(p["dx"], p["dy"]) > ESTIMATE_LIMIT for p in votes)


@mcp.tool(annotations=READ)
def alignment_verify_rigid(before: str, after: str, estimate_support: bool = False,
                           only_if_useful_v2: bool = False) -> dict:
    """Measure rigid landmarks. Optional grid support never certifies alignment.

    only_if_useful_v2 skips a grid that graded_v2 cannot use. Default requests are unchanged.
    """
    a, first = _read(before)
    b, second = _read(after)
    result = inspect_rigid(a, b)
    requested = estimate_support is True and result["status"] == "unknown"
    if requested and (not only_if_useful_v2 or rigid_may_use_grid(result)):
        from algorithms.registration.estimate import estimate_grid
        result["estimate_grid"] = estimate_grid(a, b)
    elif requested and only_if_useful_v2:
        result["grid_schedule"] = "skipped_unchangeable_decision"
    return dict(inputs=dict(before=first, after=second), **result)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    mcp.run(transport="stdio")
