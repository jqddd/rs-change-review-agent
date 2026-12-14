"""Read geometry from the pinned legacy MCP service for one actual target tile."""

import json
from math import hypot, isfinite
from pathlib import Path

from PIL import Image

from agent_framework.scene_geometry import (
    GeometryCheck, GeometryStatus, PairBinding, bind_file, legacy_geometry_status,
)

SERVICE = "quality_registration"
PHASE = "alignment_inspect_with_local_motion"
RIGID = "alignment_verify_rigid"
NATIVE_SIZE = (256, 256)


def _result(envelope: dict, tool: str) -> dict:
    if not isinstance(envelope, dict) or type(envelope.get("isError")) is not bool:
        raise ValueError(f"{tool}: invalid MCP envelope")
    if envelope["isError"]:
        raise RuntimeError(f"{tool}: MCP returned isError")
    data = envelope.get("structuredContent")
    if data is None:
        blocks = envelope.get("content")
        if (not isinstance(blocks, list) or len(blocks) != 1 or not isinstance(blocks[0], dict)
                or blocks[0].get("type") != "text" or not isinstance(blocks[0].get("text"), str)):
            raise ValueError(f"{tool}: missing MCP result")
        data = json.loads(blocks[0]["text"])
    if not isinstance(data, dict):
        raise ValueError(f"{tool}: expected an object result")
    if set(data) == {"result"} and isinstance(data["result"], dict):
        data = data["result"]
    if data.get("status") not in ("aligned", "misaligned", "unknown", "refused"):
        raise ValueError(f"{tool}: unexpected geometry status")
    if not isinstance(data.get("reason"), str) or not data["reason"]:
        raise ValueError(f"{tool}: missing geometry reason")
    return data


def _same_path(raw: str, expected: Path) -> bool:
    return isinstance(raw, str) and Path(raw).is_absolute() and Path(raw).resolve(strict=True) == expected


def _check_binding(phase: dict, rigid: dict, pair: PairBinding) -> None:
    if phase.get("method") != "phase" or rigid.get("method") != "opencv_reciprocal_template_v1":
        raise ValueError("unexpected legacy geometry method")
    for role, bound in (("before", pair.before), ("after", pair.after)):
        phase_input = phase["input_metadata"]["image_" + role]
        rigid_input = rigid["inputs"][role]
        if not (_same_path(phase_input["path"], bound.path) and _same_path(rigid_input["path"], bound.path)
                and phase_input["shape"] == [256, 256, 3] and rigid_input["sha256"] == bound.sha256):
            raise ValueError(f"geometry receipt input mismatch: {role}")


def _number(value: object) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _within(values: object, count: int, high: float) -> bool:
    return (isinstance(values, list) and len(values) == count
            and all(_number(value) and 0 <= value <= high for value in values))


def _rigid_identity(rigid: dict) -> bool:
    """Check the prerequisites of the legacy rigid tool's aligned business result."""
    anchors = rigid.get("anchors")
    if not isinstance(anchors, list) or len(anchors) < 6:
        return False
    if (type(rigid.get("inliers")) is not int or rigid["inliers"] != len(anchors)
            or type(rigid.get("quadrants")) is not int or rigid["quadrants"] != 4):
        return False
    hull = rigid.get("hull_fraction")
    if (not _number(hull) or not .25 <= hull <= 1
            or not _within(rigid.get("residuals"), len(anchors), 1)
            or not _within(rigid.get("corner_displacements"), 4, 1)
            or rigid["reason"] != "distributed_identity_within_one_pixel"
            or rigid.get("local_motion_check", {}).get("status") != "no_verified_displacement"):
        return False
    locations = set()
    quadrants = set()
    for anchor in anchors:
        if not isinstance(anchor, dict):
            return False
        point = [anchor.get(key) for key in ("x", "y", "dx", "dy")]
        if not all(_number(value) for value in point):
            return False
        x, y, dx, dy = point
        if (not all(0 <= value < 256 for value in (x, y, x + dx, y + dy))
                or hypot(dx, dy) > 1.5):
            return False
        locations.add((x, y))
        quadrants.add((x >= 128, y >= 128))
    return len(locations) == len(anchors) and len(quadrants) == 4


def _landmark_conflict(rigid: dict) -> str | None:
    """Distinguish the service's combined rejection using its existing fit checks."""
    if rigid["status"] != "unknown" or rigid["reason"] != "inconsistent_or_localized_landmarks":
        return None
    anchors = rigid.get("anchors")
    if not isinstance(anchors, list) or len(anchors) < 6:
        return "rigid_landmark_failure_unresolved"
    count = len(anchors)
    inliers, residuals = rigid.get("inliers"), rigid.get("residuals")
    count_known = type(inliers) is int and 0 <= inliers <= count
    residuals_known = _within(residuals, count, float("inf"))
    if (count_known and inliers < count) or (residuals_known and max(residuals) > 1):
        return "rigid_landmark_inconsistency"
    quadrants, hull = rigid.get("quadrants"), rigid.get("hull_fraction")
    if (count_known and residuals_known and type(quadrants) is int and 1 <= quadrants <= 4
            and _number(hull) and 0 <= hull <= 1 and (quadrants < 4 or hull < .25)):
        return None
    return "rigid_landmark_failure_unresolved"


def _classify(phase: dict, rigid: dict) -> tuple[GeometryStatus, str]:
    phase_status = legacy_geometry_status(phase["status"], phase["reason"])
    rigid_status = legacy_geometry_status(rigid["status"], rigid["reason"])
    if (GeometryStatus.CONFLICT in (phase_status, rigid_status)
            or any(row.get("local_motion_check", {}).get("status") == "conflict" for row in (phase, rigid))):
        return GeometryStatus.CONFLICT, "legacy_geometry_conflict"
    landmark_conflict = _landmark_conflict(rigid)
    if landmark_conflict:
        return GeometryStatus.CONFLICT, landmark_conflict
    if rigid["status"] == "aligned":
        if not _rigid_identity(rigid):
            raise ValueError("rigid aligned result lacks required independent target evidence")
        if phase_status is GeometryStatus.MISALIGNED:
            return GeometryStatus.CONFLICT, "phase_and_rigid_disagree"
        return GeometryStatus.VERIFIED, "independent_target_identity"
    if phase_status is GeometryStatus.MISALIGNED or rigid_status is GeometryStatus.MISALIGNED:
        if phase["status"] == "aligned" and rigid_status is GeometryStatus.MISALIGNED:
            return GeometryStatus.CONFLICT, "phase_and_rigid_disagree"
        return GeometryStatus.MISALIGNED, "legacy_geometry_displacement"
    return GeometryStatus.UNKNOWN, "insufficient_independent_target_evidence"


async def measure_geometry(invoke, *, pair: PairBinding, work: Path) -> GeometryCheck:
    """Measure the full actual target on the authorized host's pinned service."""
    x, y, width, height = pair.target
    if (x, y) != (0, 0):
        raise ValueError("geometry measurement requires a target-local origin")
    target_size = (width, height)
    if not work.is_absolute() or not work.is_dir() or any(work.iterdir()):
        raise ValueError("work must be an empty absolute private directory")
    if not pair.current():
        raise ValueError("geometry input changed before measurement")
    for bound in (pair.before, pair.after):
        with Image.open(bound.path) as image:
            if image.size != target_size:
                raise ValueError("geometry input size does not match the target")

    arguments = {"before": str(pair.before.path), "after": str(pair.after.path)}
    calls = []
    if target_size == NATIVE_SIZE:
        results = []
        for tool in (PHASE, RIGID):
            envelope = await invoke(SERVICE, tool, arguments.copy())
            if not pair.current():
                raise ValueError("geometry input changed during measurement")
            results.append(_result(envelope, tool))
            calls.append({"tool": tool, "response": envelope})
        _check_binding(*results, pair)
        status, reason = _classify(*results)
    else:
        status, reason = GeometryStatus.UNKNOWN, "legacy_geometry_requires_native_rgb256"

    receipt = work / "geometry.json"
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump({"service": SERVICE, "arguments": arguments, "target": pair.target,
                   "sha256": {"before": pair.before.sha256, "after": pair.after.sha256},
                   "status": status, "reason": reason, "calls": calls}, stream,
                  ensure_ascii=False, indent=2, allow_nan=False)
    return GeometryCheck(pair, status, bind_file(receipt))
