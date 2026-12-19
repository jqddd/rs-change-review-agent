"""Target-preserving M3 repair for upright RGB pixel-grid images."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from math import ceil, floor, hypot, isfinite
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .structural import IMPLEMENTATION, MAX_SHIFT, gray, inspect


def load_rgb(path: Path, expected_sha256: str | None = None):
    """Read one immutable byte snapshot; refuse sidecars rather than lose validity."""
    if not path.is_absolute() or path.drive.startswith("\\\\"):
        raise ValueError("Expected an absolute local path")
    path = path.resolve(strict=True)
    if path.drive.startswith("\\\\") or not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("Parent repair requires plain RGB PNG/JPEG pixel grids")
    sidecars = [Path(str(path)+ext) for ext in (".msk", ".aux.xml", ".ovr", "w")]
    if any(p.exists() for p in sidecars + [path.with_suffix(e) for e in (".wld", ".tab", ".pgw", ".jgw")]):
        raise ValueError("External spatial metadata or masks require separate validation")
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("M3 source digest mismatch")
    with Image.open(BytesIO(raw)) as im:
        if (im.format not in {"PNG", "JPEG"} or im.mode != "RGB" or im.getexif().get(274, 1) != 1
                or getattr(im, "n_frames", 1) != 1 or "transparency" in im.info
                or any("nodata" in key.lower().replace("_", "") for key in im.info)
                or str(im.info.get("fully_valid", "")).lower() == "false"):
            raise ValueError("M3 requires a single upright fully valid RGB parent")
        if im.format == "PNG" and raw[24] != 8:
            raise ValueError("Only 8-bit PNG parents are supported")
        return np.asarray(im), digest


def windows(first, second, x: int, y: int):
    if (first.shape != second.shape or first.ndim != 3 or first.shape[2] != 3
            or first.dtype != np.uint8 or second.dtype != np.uint8):
        raise ValueError("Expected two matching uint8 RGB grids")
    if (type(x) is not int or type(y) is not int or min(x, y) < 0
            or y+256 > first.shape[0] or x+256 > first.shape[1]):
        raise ValueError("Target must be an in-bounds 256x256 window in T1 pixel coordinates")
    return first[y:y+256, x:x+256], second[y:y+256, x:x+256]


def propose(parent_after, x, y, phase, rigid):
    """Sample an unapproved candidate once. Never fill missing pixels or fit to labels."""
    meta = dict(proposed=False, reason="no_supported_translation", target=[x, y, 256, 256])
    if (phase.get("implementation") != IMPLEMENTATION or rigid.get("implementation") != IMPLEMENTATION
            or phase.get("status") != "misaligned" or rigid.get("status") not in ("misaligned", "unknown")
            or any(row.get("local_motion_check", {}).get("status") == "conflict" for row in (phase, rigid))):
        return meta, None
    candidate = phase.get("proposal", {})
    if candidate.get("eligible") is not True or candidate.get("reason") != "corroborated_translation":
        return meta, None
    dx, dy = candidate["sampling_offset"]
    if (not all(type(i) in (float, int) and isfinite(i) for i in (dx, dy))
            or not 1 < hypot(dx, dy) <= MAX_SHIFT):
        raise ValueError("Invalid M3 translation")
    # Reject incompatible rigid motion. In particular, never correct rotation by translation.
    if rigid["status"] == "misaligned":
        angle = np.radians(rigid["rotation_degrees"])
        c, s = np.cos(angle), np.sin(angle)
        tx, ty = rigid["translation"]
        mismatch = max(hypot(u*(c-1)-v*s+tx-dx, u*s+v*(c-1)+ty-dy)
                       for u in (0, 255) for v in (0, 255))
        if mismatch > 1.0:
            return dict(meta, reason="nontranslation_or_inconsistent_motion"), None
    # Quantise only sub-tenth-pixel remainders. Record the sampling actually used.
    dx, dy = (round(i) if abs(i-round(i)) < .10 else i for i in (dx, dy))
    meta.update(sampling_offset=[dx, dy], convention="T2(x+dx,y+dy) on the original T1 grid")
    h, w = parent_after.shape[:2]
    if floor(x+dx) < 0 or floor(y+dy) < 0 or ceil(x+255+dx) >= w or ceil(y+255+dy) >= h:
        return dict(meta, reason="missing_real_border_pixels"), None
    if isinstance(dx, int) and isinstance(dy, int):
        corrected = parent_after[y+dy:y+dy+256, x+dx:x+dx+256].copy()
        method = "integer_crop"
    else:
        # Input is already bounded to the real source, including all bilinear neighbours.
        x_grid, y_grid = np.meshgrid(np.arange(256, dtype=np.float32), np.arange(256, dtype=np.float32))
        corrected = cv2.remap(parent_after, x_grid+x+dx, y_grid+y+dy, cv2.INTER_LINEAR)
        method = "bilinear"
    return dict(meta, proposed=True, reason="requires_recheck", sampling=method), corrected


def evaluate(first, second, x: int, y: int, *, allow_repair: bool):
    """Return the accepted pair or None and both complete measurements. No inferred permission."""
    if type(allow_repair) is not bool:
        raise ValueError("Expected a boolean repair setting")
    a, b = windows(first, second, x, y)
    initial = inspect(gray(a), gray(b))
    report = dict(implementation=IMPLEMENTATION, target=[x, y, 256, 256], initial=initial,
                  accepted=False, repaired=False, reason=initial["reason"], status=initial["status"])
    if initial["alignment_verified"]:
        return dict(report, accepted=True), (a, b)
    if not allow_repair or initial["status"] != "misaligned":
        return report, None
    repair, proposed = propose(second, x, y, initial["phase"], initial["rigid"])
    report["repair"] = repair
    if proposed is None:
        return dict(report, reason=repair["reason"]), None
    recheck = inspect(gray(a), gray(proposed))
    report["recheck"] = recheck
    if not recheck["alignment_verified"]:
        return dict(report, reason="registration_recheck_failed"), None
    return dict(report, accepted=True, repaired=True, status="aligned",
                reason="verified_after_translation"), (a, proposed)
