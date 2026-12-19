"""Read and bind a strict RGB256 target result, including both dates and its origin."""
from hashlib import file_digest
import json
from math import cos, hypot, isclose, isfinite, radians, sin
from pathlib import Path

TOOL = "rs_check_image_alignment"
STRUCTURAL = "scene_m3_structure_3"


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _within(values, count, maximum):
    return (isinstance(values, list) and len(values) == count and
            all(type(v) in (int, float) and isfinite(v) and 0 <= v <= maximum for v in values))


def _hull_fraction(points):
    """Compute the convex hull on each grid, independently of the service summary."""
    def chain(seq):
        edge = []
        for x, y in seq:
            while len(edge) >= 2:
                a, b = edge[-2]
                c, d = edge[-1]
                if (c-a)*(y-b) > (d-b)*(x-a):
                    break
                edge.pop()
            edge.append((x, y))
        return edge[:-1]

    ordered = sorted(points)
    polygon = chain(ordered) + chain(reversed(ordered))
    return abs(sum(x*v - y*u for (x, y), (u, v) in zip(polygon, polygon[1:]+polygon[:1]))) / (2*65536)


def check_structural_identity(r):
    """Bind a reported identity to the actual points and rigid fit. No OpenCV needed."""
    anchors = r["anchors"]
    n = len(anchors)
    if (r["implementation"] != STRUCTURAL or r["status"] != "aligned"
            or r["reason"] != "distributed_identity_within_one_pixel"
            or r["local_motion_check"]["status"] != "no_verified_displacement"
            or n < 6 or n != r["inliers"] or r["quadrants"] != 4
            or not _within(r["hulls"], 2, 1) or min(r["hulls"]) < .25
            or not _within(r["residuals"], n, 1) or not _within(r["corner_displacements"], 4, 1)):
        raise ValueError("Missing strict geometry evidence")
    tx, ty = r["translation"]
    angle = r["rotation_degrees"]
    if not all(type(v) in (int, float) and isfinite(v) for v in (tx, ty, angle)):
        raise ValueError("Invalid rigid parameters")
    c, s = cos(radians(angle)), sin(radians(angle))

    def displacement(x, y, dx=0., dy=0.):
        return hypot(x*(c-1)-y*s+tx-dx, x*s+y*(c-1)+ty-dy)

    for corner, value in zip(((0, 0), (255, 0), (255, 255), (0, 255)), r["corner_displacements"]):
        if not isclose(displacement(*corner), value, abs_tol=1e-6):
            raise ValueError("M3 corner and fit disagree")
    grids = (set(), set())
    for p, err in zip(anchors, r["residuals"]):
        x, y, dx, dy = (p[k] for k in ("x", "y", "dx", "dy"))
        if (not all(type(v) in (int, float) and isfinite(v) for v in (x, y, dx, dy))
                or hypot(dx, dy) > 1.5 or not isclose(displacement(x, y, dx, dy), err, abs_tol=1e-6)):
            raise ValueError("M3 landmark and fit disagree")
        grids[0].add((x, y))
        grids[1].add((x+dx, y+dy))
    for points, hull in zip(grids, r["hulls"]):
        if (len(points) != n or any(not (0 <= x < 256 and 0 <= y < 256) for x, y in points)
                or len({(x >= 128, y >= 128) for x, y in points}) != 4
                or not isclose(_hull_fraction(points), hull, abs_tol=1e-6)):
            raise ValueError("M3 landmark coverage and receipt disagree")


def _require_verified(report):
    """Verify the MCP receipt in the lightweight agent without importing the CV runtime."""
    repaired = report["repaired"]
    if type(repaired) is not bool or report["status"] != "aligned" or report["implementation"] != STRUCTURAL:
        raise ValueError("Invalid M3 decision")
    if repaired:
        proposal = report["initial"]["phase"]["proposal"]
        repair = report["repair"]
        initial = report["initial"]
        if (report["allow_repair"] is not True or initial["status"] != "misaligned"
                or initial["phase"]["status"] != "misaligned" or initial["rigid"]["status"] not in ("misaligned", "unknown")
                or any(initial[k]["implementation"] != STRUCTURAL or
                       initial[k]["local_motion_check"]["status"] == "conflict" for k in ("rigid", "phase"))
                or proposal["reason"] != "corroborated_translation"
                or proposal["eligible"] is not True or not 1 < hypot(*proposal["sampling_offset"]) <= 12
                or repair["target"] != report["target"] or repair["proposed"] is not True
                or repair["sampling"] not in ("bilinear", "integer_crop")
                or not isinstance(report["recheck_quality_flags"], list)):
            raise ValueError("Invalid M3 repair receipt")
        expected = [round(v) if abs(v-round(v)) < .1 else v for v in proposal["sampling_offset"]]
        if expected != repair["sampling_offset"]:
            raise ValueError("M3 proposal and sampling disagree")
    final = report["recheck" if repaired else "initial"]
    r = final["rigid"]
    if (final["alignment_verified"] is not True or final["status"] != "aligned"
            or final["phase"]["status"] not in ("aligned", "unknown")
            or final["phase"]["local_motion_check"]["status"] == "conflict"
            or final["phase"]["implementation"] != STRUCTURAL):
        raise ValueError("Missing strict geometry evidence")
    check_structural_identity(r)


def prepare_window(invoke, images, xy, output, *, allow_repair=False):
    """Use only MCP artifacts verified inside this run. Never relax an inconclusive result."""
    if (len(xy) != 2 or any(type(v) is not int or v < 0 for v in xy)
            or type(allow_repair) is not bool):
        raise ValueError("Invalid M3 window")
    paths = [images["image_before"], images["image_after"]]
    source = [digest(path) for path in paths]
    record = invoke(TOOL, dict(**images, output_dir=str(output), target_x=xy[0], target_y=xy[1],
                               allow_repair=allow_repair))
    if not record.get("ok"):
        return None, {"reason": record.get("error", "m3_tool_failed")}
    if record.get("tool") != TOOL:
        raise ValueError("Unexpected M3 tool")
    result = record["result"]
    info = result["diagnostics"]
    if (result["summary"] != "target_alignment" or info["target"] != [*xy, 256, 256]
            or info["allow_repair"] is not allow_repair
            or (info["repaired"] and not allow_repair)
            or info["source_sha256"] != source or [digest(path) for path in paths] != source):
        raise ValueError("M3 target or source mismatch")
    evidence = {p["path"]: p["sha256"] for p in record["verified_artifacts"]}

    def artifact(kind):
        path, = [a["path"] for a in result["artifacts"] if a["kind"] == kind]
        if (not Path(path).is_absolute() or not Path(path).resolve().is_relative_to(output.resolve())
                or digest(path) != evidence.get(path)):
            raise ValueError("Unbound M3 artifact")
        return path

    receipt = artifact("geometry_evidence")
    report = json.loads(Path(receipt).read_text(encoding="utf-8"))
    if any(report.get(k) != v for k, v in info.items()):
        raise ValueError("M3 receipt does not match diagnostics")
    info = dict(info, receipt=receipt, receipt_sha256=evidence[receipt])
    if "initial" in report:
        from .m3_policy import GRID_POLICY, measurement_advice
        info["m3_advice"] = measurement_advice(
            report["initial"], verified=report["accepted"], repaired=report["repaired"],
            repair_reason=report["reason"], policy=GRID_POLICY)
    if info["accepted"] is not True:
        return None, info
    _require_verified(report)
    a, b = artifact("verified_before"), artifact("verified_after")
    if [evidence[a], evidence[b]] != info["verified_sha256"]:
        raise ValueError("M3 verified image hash mismatch")
    return dict(image_before=a, image_after=b), info
