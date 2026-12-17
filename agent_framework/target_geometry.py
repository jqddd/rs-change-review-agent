"""Verify one 256-pixel target in native parent coordinates using local registration tools."""
import argparse
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

REPO = Path(__file__).resolve().parents[1]
QUICK = REPO / "work/scene-c-quickstart"
EDGE = 256
MAX_EDGE = 2048
MAX_BYTES = 16 * 1024 * 1024


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def check_source(path):
    if not 0 < path.stat().st_size <= MAX_BYTES:
        raise ValueError("input_size_outside_1_byte_to_16_MiB")
    suffixes = [".msk", ".aux.xml", ".ovr", "w"]
    sidecars = [Path(str(path) + suffix) for suffix in suffixes]
    sidecars.extend(path.with_suffix(ext) for ext in (".pgw", ".jgw", ".jpw", ".wld", ".prj"))
    if path.name.lower() in {"aligned.png", "corrected.png"}:
        sidecars.append(path.with_name("valid.png"))
    if path.name.lower() in {"target-t2-corrected.png", "target-t2-original.png", "target-t1.png"}:
        sidecars.append(path.with_name("target-support.png"))
    if any(item.exists() for item in sidecars):
        raise ValueError("input_has_external_validity_or_grid_metadata")


def read_source(path):
    check_source(path)
    with path.open("rb") as stream:
        if not 0 < os.fstat(stream.fileno()).st_size <= MAX_BYTES:
            raise ValueError("input_size_outside_1_byte_to_16_MiB")
        data = stream.read(MAX_BYTES + 1)
    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError("input_size_outside_1_byte_to_16_MiB")
    return data


def load_image(path):
    import numpy as np
    from PIL import Image

    data = read_source(path)
    with Image.open(BytesIO(data)) as image:
        if (image.mode != "RGB" or image.format not in {"PNG", "JPEG"} or
                max(image.size) > MAX_EDGE or min(image.size) < EDGE or getattr(image, "n_frames", 1) != 1):
            raise ValueError("expected_self_contained_RGB_PNG_JPEG_256_to_2048")
        if image.format == "PNG" and data[24:26] != bytes((8, 2)):
            raise ValueError("expected_uint8_RGB")
        image.load()
        if ("transparency" in image.info or image.getexif().get(274, 1) != 1 or
                any("nodata" in key.lower().replace("_", "") for key in image.info)):
            raise ValueError("input_validity_or_orientation_requires_grid_adapter")
        return np.array(image), digest(data)


def fitting_origin(width, height, x, y):
    # Prefer phase evidence from outside the target; targets without space use their own phase spectrum.
    corners = [(lx, ly) for lx in (0, width-EDGE) for ly in (0, height-EDGE)]
    disjoint = [(lx, ly) for lx, ly in corners if abs(lx-x) >= EDGE or abs(ly-y) >= EDGE]
    return min(disjoint, key=lambda p: (p[0]-x)**2 + (p[1]-y)**2, default=(x, y))


def roma_context_origin(width, height, x, y):
    from agent_framework.target_matcher import ROMA_CONTEXT_LIMIT

    # A full 24-pixel gap keeps every allowed source sample out of the fitting crop.
    step = EDGE + ROMA_CONTEXT_LIMIT
    for left, top in ((x-step, y), (x+step, y), (x, y-step), (x, y+step)):
        if 0 <= left <= width-EDGE and 0 <= top <= height-EDGE:
            return left, top
    return None


def sample_target(image, x, y, dx, dy):
    import cv2
    import numpy as np

    # OpenCV linear interpolation uses a 1/32-pixel table; compute support on the same grid.
    dx, dy = (round(float(v) * 32) / 32 for v in (dx, dy))
    rows, cols = np.indices((EDGE, EDGE), dtype=np.float32)
    sx, sy = cols + x + dx, rows + y + dy
    valid = (sx >= 0) & (sy >= 0) & (sx <= image.shape[1]-1) & (sy <= image.shape[0]-1)
    result = cv2.remap(image, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    result[~valid] = 0
    return result, valid, [dx, dy]


def run_fallback(method, paths, target, folder, context_paths=()):
    directory = folder / method
    log_path = directory / "tool.log"
    args = [sys.executable, "-B", str(Path(__file__).with_name("target_matcher.py")), method,
            *map(str, paths), *map(str, target), *map(str, context_paths), str(directory)]
    try:
        directory.mkdir()
        with log_path.open("wb") as log:
            result = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, timeout=90, check=False)
        if result.returncode:
            return {"tool": method, "status": "error", "reason": "see_tool_log", "log": str(log_path)}
        # Keep nonstandard numeric tokens legible in the strict JSON receipt.
        row = json.loads((directory / "proposal.json").read_text(encoding="utf-8"), parse_constant=str)
        if not isinstance(row, dict) or row.get("status") not in ("accepted", "rejected", "error", "timeout"):
            raise ValueError("invalid_fallback_receipt")
        row.setdefault("tool", method)
        return row
    except subprocess.TimeoutExpired:
        return {"tool": method, "status": "timeout", "reason": "90s_limit", "log": str(log_path)}
    except (OSError, ValueError) as exc:
        return {"tool": method, "status": "error", "reason": f"{type(exc).__name__}: {exc}", "log": str(log_path)}


def hard_conflict(proof, sampling_xy=None):
    """A translation may cancel consistent displacement, never contradictory local motion."""
    if not isinstance(proof, dict) or not isinstance(proof.get("anchors"), list):
        return True
    reason = proof.get("reason")
    if ((proof.get("local_motion_check") or {}).get("status") == "conflict"
            or reason == "conflicting_local_displacement"
            or ("inliers" in proof and proof["inliers"] != len(proof["anchors"]))
            or any(not 0 <= r <= 1 for r in proof.get("residuals", []))):
        return True
    sx, sy = sampling_xy or (0, 0)
    if (sx, sy) == (0, 0) and (proof.get("status") == "misaligned" or
            reason in {"outside_identity_tolerance", "distributed_displacement"}):
        return True
    if any(any(type(p[k]) not in (int, float) for k in ("dx", "dy"))
           or not math.hypot(p["dx"]-sx, p["dy"]-sy) <= 1.5 for p in proof["anchors"]):
        return True
    # A distributed fit constrains the corners too, including motion in the 1..1.5 px band.
    if proof.get("quadrants") == 4 and proof.get("hull_fraction", 0) >= .25:
        matrix = proof.get("matrix")
        if matrix is not None:
            (a, b, tx), (c, d, ty) = matrix
            return any(not math.hypot((a-1)*x+b*y+tx-sx, c*x+(d-1)*y+ty-sy) <= 1
                       for x in (0, 255) for y in (0, 255))
    return False


def roma_match_support(row):
    raw, usable, cells = (row[k] for k in ("raw_count", "usable_matches", "support_cells"))
    return (all(type(v) is int for v in (raw, usable, cells)) and 20 <= usable <= raw <= 1024
            and 4 <= cells <= min(64, usable))


def roma_context_valid(receipt, pair, sources):
    import numpy as np
    from PIL import Image
    from agent_framework.target_matcher import ROMA_CONTEXT_AGREEMENT, ROMA_CONTEXT_LIMIT, ROMA_LEGACY_LIMIT

    attempts = [r for r in receipt["attempts"] if r.get("tool") == "roma"]
    if len(attempts) != 1:
        return False
    attempt = attempts[0]
    if (attempt.get("reason") != "roma_adjacent_context_translation" or not roma_match_support(attempt)
            or attempt.get("status") != "accepted" or receipt.get("proposal_tool") != "roma"):
        return False
    context = attempt["context"]
    legacy = [attempt["estimated_dx"], attempt["estimated_dy"]]
    shift = [context["dx"], context["dy"]]
    if not all(type(v) in (int, float) and math.isfinite(v) for v in legacy + shift):
        return False
    distance = math.dist(legacy, shift)
    sampling = receipt["sampling_t1_to_t2_xy"]
    forward = receipt["forward_t2_to_t1_xy"]
    proposed = receipt["proposed_sampling_t1_to_t2_xy"]
    if any(len(values) != 2 or not all(type(v) in (int, float) and math.isfinite(v) for v in values)
           for values in (sampling, forward, proposed)):
        return False
    if (not ROMA_LEGACY_LIMIT < max(map(abs, legacy)) <= ROMA_CONTEXT_LIMIT
            or max(map(abs, shift)) > ROMA_CONTEXT_LIMIT or distance > ROMA_CONTEXT_AGREEMENT
            or type(context["target_agreement_px"]) not in (int, float)
            or not math.isclose(distance, context["target_agreement_px"], abs_tol=1e-9)
            or shift != [attempt["dx"], attempt["dy"]]
            or [-v for v in shift] != proposed
            or [round(-v * 32) / 32 for v in shift] != sampling
            or [-v for v in sampling] != forward):
        return False
    disagreement = context["fit_disagreement_px"]
    if (context["status"] != "measured" or context["reason"] != "roma_context_translation"
            or not roma_match_support(context)
            or type(context["quadrants"]) is not int or context["quadrants"] != 4
            or type(context["support_hull_fraction"]) not in (int, float)
            or not .25 <= context["support_hull_fraction"] <= 1
            or len(disagreement) != 2 or any(type(v) not in (int, float) for v in disagreement)
            or not 0 <= disagreement[0] <= disagreement[1] <= 1.5):
        return False
    x, y, _, _ = receipt["target_xywh"]
    origin = roma_context_origin(*receipt["parent_wh"], x, y)
    if origin is None or attempt["context_xywh"] != [*origin, EDGE, EDGE]:
        return False
    paths = [Path(p) for p in attempt["context_paths"]]
    folder = Path(receipt["t1_path"]).resolve().parent
    if (len(paths) != 2 or any(p.resolve().parent != folder for p in paths)
            or [digest(p.read_bytes()) for p in paths] != context["input_sha256"]):
        return False
    if sources is None:
        return False
    fx, fy = origin
    original_t2 = folder / "target-t2-original.png"
    originals = [Path(pair["before"]["path"]), original_t2]
    if (original_t2.resolve().parent != folder or
            attempt["input_sha256"] != [pair["before"]["sha256"], digest(original_t2.read_bytes())]):
        return False
    for role, fit_path, target_path in zip(("t1", "t2"), paths, originals):
        data = read_source(Path(sources[role]))
        if digest(data) != receipt["source_sha256"][role]:
            return False
        with (Image.open(BytesIO(data)) as original, Image.open(fit_path) as fitting,
              Image.open(target_path) as target_tile):
            if (list(original.size) != receipt["parent_wh"] or fitting.size != (EDGE, EDGE)
                    or fitting.mode != "RGB" or original.crop((fx, fy, fx+EDGE, fy+EDGE)).tobytes() != fitting.tobytes()
                    or target_tile.size != (EDGE, EDGE) or target_tile.mode != "RGB"
                    or original.crop((x, y, x+EDGE, y+EDGE)).tobytes() != target_tile.tobytes()):
                return False
            if role == "t2":
                parent = np.asarray(original)
    mask = Path(receipt["valid_mask_path"])
    if (mask.resolve().parent != folder or digest(mask.read_bytes()) != receipt["valid_mask_sha256"]):
        return False
    with Image.open(mask) as valid, Image.open(pair["after"]["path"]) as corrected:
        return (valid.mode == "L" and valid.size == (EDGE, EDGE) and (np.asarray(valid) == 255).all()
                and corrected.mode == "RGB" and corrected.size == (EDGE, EDGE)
                and matches_parent_sampling(parent, x, y, sampling, np.asarray(corrected)))


def matches_parent_sampling(parent, x, y, sampling, corrected):
    import numpy as np

    # Verify OpenCV's 1/32-pixel linear samples without importing OpenCV in the Agent runtime.
    dx, dy = (divmod(round(v * 32), 32) for v in sampling)
    x, y = x + dx[0], y + dy[0]
    ox, oy = int(dx[1] != 0), int(dy[1] != 0)
    height, width = parent.shape[:2]
    if not (0 <= x <= width-EDGE-ox and 0 <= y <= height-EDGE-oy):
        return False
    weighted = np.zeros((EDGE, EDGE, 3), dtype=np.int32)
    for ly, wy in ((0, 32-dy[1]), (oy, dy[1])):
        for lx, wx in ((0, 32-dx[1]), (ox, dx[1])):
            if wx and wy:
                source = parent[y+ly:y+ly+EDGE, x+lx:x+lx+EDGE].astype(np.int32)
                weighted += source * (wx * wy)
    return np.array_equal((weighted + 512) // 1024, corrected)


def target_identity(receipt, pair, sources=None):
    """Consumer-side check of the exact target, full support and selected independent controls."""
    from agent_framework.evidence_gates import rigid_identity
    from agent_framework.target_landmarks import METHOD, PATCH, comparison, coverage, measured_identity, paired_support
    from agent_framework.target_matcher import ROMA_LEGACY_LIMIT

    try:
        proof = receipt["independent"]
        strict = receipt["strict_after"]
        scope = {k: receipt[k] for k in ("source_sha256", "target_xywh", "valid_mask_sha256", "sampling_t1_to_t2_xy")}
        if (not isinstance(proof, dict) or proof.get("scope") != scope or proof.get("inputs") != pair
                or strict["method"] != "opencv_reciprocal_template_v1" or strict["inputs"] != pair
                or hard_conflict(strict)
                or any(digest(Path(v["path"]).read_bytes()) != v["sha256"] for v in pair.values())
                or receipt["valid_pixels"] != EDGE**2 or receipt["total_pixels"] != EDGE**2
                or receipt["repair_count"] != int(any(receipt["sampling_t1_to_t2_xy"]))):
            return False
        if proof.get("method") == METHOD:
            motion = proof.get("local_motion_check") or {}
            if (proof.get("status") != "aligned" or proof.get("patch_size") != PATCH
                    or motion.get("method") != "reciprocal_local_motion_v1"
                    or motion.get("status") != "no_verified_displacement"):
                return False
            anchors = proof["anchors"]
            for a in anchors:
                cx, cy = a["x"], a["y"]
                ix, iy = a["integer_dx"], a["integer_dy"]
                if (any(type(v) is not int for v in (cx, cy, ix, iy))
                        or not all(PATCH//2 <= c <= EDGE-PATCH//2 for c in (cx, cy, cx+ix, cy+iy))
                        or not all(.75 <= a[k] <= 1.00001 for k in ("score", "reverse_score"))
                        or not all(.10 <= a[k] <= 2 for k in ("margin", "reverse_margin"))
                        or not (0 <= a["return_error_px"] <= 1 and .30 <= a["phase_response"])
                        or not math.hypot(a["dx"]-ix, a["dy"]-iy) <= 1.5):
                    return False
            if (len({(a["x"], a["y"]) for a in anchors}) != len(anchors)
                    or not measured_identity(anchors)[0]):
                return False
        elif not rigid_identity(proof, pair):
            return False
        extended_roma = ("roma_disjoint_context" in receipt or "repair_validation" in receipt
                         or any(r.get("reason") == "roma_adjacent_context_translation"
                                for r in receipt.get("attempts", [])))
        if extended_roma:
            if (receipt.get("roma_disjoint_context") is not True or type(receipt["repair_count"]) is not int
                    or receipt["repair_count"] != 1
                    or not roma_context_valid(receipt, pair, sources)):
                return False
            if proof["method"] != METHOD:
                if ({k: v for k, v in proof.items() if k != "scope"}
                        != {k: v for k, v in strict.items() if k != "scope"}):
                    return False
                quadrants, hull = coverage(proof["anchors"])
                if quadrants != 4 or hull < .25:
                    return False
        elif receipt.get("proposal_tool") == "roma" and (
                max(map(abs, receipt["sampling_t1_to_t2_xy"])) > ROMA_LEGACY_LIMIT):
            return False
        if receipt["repair_count"]:
            original = receipt["independent_before"]
            original_path = Path(pair["before"]["path"]).with_name("target-t2-original.png")
            before_strict = receipt["strict_before"]
            if (original["method"] != proof["method"] or original["inputs"]["before"] != pair["before"]
                    or original["inputs"]["after"] != {"path": str(original_path),
                                                       "sha256": digest(original_path.read_bytes())}
                    or before_strict["inputs"] != original["inputs"]
                    or before_strict["method"] != "opencv_reciprocal_template_v1"
                    or hard_conflict(before_strict, receipt["sampling_t1_to_t2_xy"])):
                return False
            paired = comparison(original["anchors"], proof["anchors"])
            if paired != receipt["paired_residuals"]:
                return False
            if extended_roma and hard_conflict(original, receipt["sampling_t1_to_t2_xy"]):
                return False
            if extended_roma and not paired_support(paired):
                motion = proof.get("local_motion_check") or {}
                return (receipt.get("repair_validation") == "disjoint_roma_post_identity"
                        and proof["method"] == METHOD
                        and motion.get("method") == "reciprocal_local_motion_v1"
                        and motion.get("status") == "no_verified_displacement")
            if extended_roma and "repair_validation" in receipt:
                return False
            return paired["improved"]
        return True
    except (AttributeError, KeyError, TypeError, ValueError, OSError, ArithmeticError):
        return False


def geometry(t1, t2, target, folder):
    import numpy as np
    from PIL import Image
    sys.path.insert(0, str(REPO))
    from algorithms.quality_registration_mcp import rigid_evidence
    from algorithms.registration.inference import AlignmentInspector
    from agent_framework.evidence_gates import RECHECK_REASONS, rigid_identity
    from agent_framework.target_landmarks import comparison, measure, paired_support

    result = dict(status="stopped", target_xywh=list(target), attempts=[], independent=None,
                  total_pixels=EDGE**2, valid_pixels=0, repair_count=0,
                  coordinates="T1 raw parent pixel centers; x right, y down; target uses xywh")
    (a, ah), (b, bh) = (load_image(path) for path in (t1, t2))
    result["source_sha256"] = {"t1": ah, "t2": bh}
    if a.shape != b.shape:
        return result | {"reason": "different_parent_dimensions"}
    height, width = a.shape[:2]
    x, y, w, h = target
    if w != EDGE or h != EDGE or not (0 <= x <= width-w and 0 <= y <= height-h):
        return result | {"reason": "target_outside_parent_or_not_256_square"}
    result["parent_wh"] = [width, height]

    def png(name, data):
        path = folder / (name + ".png")
        Image.fromarray(data).save(path)
        return path

    first = png("target-t1", a[y:y+h, x:x+w])
    original = png("target-t2-original", b[y:y+h, x:x+w])
    fx, fy = fitting_origin(width, height, x, y)
    fit_pair = (first, original) if (fx, fy) == (x, y) else tuple(
        png("fit-" + role, image[fy:fy+h, fx:fx+w]) for role, image in (("t1", a), ("t2", b)))
    phase = AlignmentInspector().inspect(*fit_pair)
    phase["fit_xywh"] = [fx, fy, EDGE, EDGE]
    phase["inputs_sha256"] = [digest(p.read_bytes()) for p in fit_pair]
    phase["tool"] = "alignment_inspect"
    result["attempts"].append(phase)

    measurements = {}

    def expected(second):
        return {role: {"path": str(path), "sha256": digest(path.read_bytes())}
                for role, path in (("before", first), ("after", second))}

    def measurement(second, adaptive):
        key = (second, adaptive)
        if key not in measurements:
            measurements[key] = (measure(first, second) if adaptive
                                 else rigid_evidence.verify(first, second))
        return measurements[key]

    def verify(second):
        result["strict_after"] = measurement(second, False)
        for adaptive in (False, True):
            proof = measurement(second, adaptive)
            result["independent"] = proof
            motion = proof.get("local_motion_check") or {}
            if motion.get("status") == "conflict":
                return False
            if not adaptive:
                if hard_conflict(proof):
                    return False
                if not rigid_identity(proof, expected(second)):
                    continue
            elif proof["status"] != "aligned":
                return False
            if second != original:
                before = measurement(original, adaptive)
                result["independent_before"] = before
                paired = comparison(before["anchors"], proof["anchors"])
                result["paired_residuals"] = paired
                if result.get("roma_disjoint_context"):
                    if hard_conflict(before, result["sampling_t1_to_t2_xy"]):
                        return False
                    if not paired_support(paired):
                        if not adaptive:
                            continue
                        result["repair_validation"] = "disjoint_roma_post_identity"
                        return True
                if not paired["improved"]:
                    continue
            return True
        return False

    def attach(second, valid):
        mask = png("target-support", valid.astype("uint8") * 255)
        for key, path in (("t1", first), ("t2", second), ("valid_mask", mask)):
            result[key+"_path"] = str(path)
            result[key+"_sha256"] = digest(path.read_bytes())
        result["valid_pixels"] = int(valid.sum())

    def ready(reason):
        result["independent"]["scope"] = {k: result[k] for k in (
            "source_sha256", "target_xywh", "valid_mask_sha256", "sampling_t1_to_t2_xy")}
        pair = {role: {"path": result[key+"_path"], "sha256": result[key+"_sha256"]}
                for role, key in (("before", "t1"), ("after", "t2"))}
        if not target_identity(result, pair, {"t1": t1, "t2": t2}):
            return result | {"reason": "target_proof_failed_contract"}
        return result | {"status": "ready", "reason": reason}

    direct = (phase["status"] in {"aligned", "misaligned"} or (fx, fy) != (x, y)
              or (phase["status"] == "unknown" and phase["reason"] in RECHECK_REASONS))
    if direct and verify(original):
        attach(original, np.ones((h, w), dtype=bool))
        result.update(sampling_t1_to_t2_xy=[0, 0], forward_t2_to_t1_xy=[0, 0])
        return ready("verified_target_identity")
    if phase["status"] == "refused" and (fx, fy) == (x, y):
        return result | {"reason": phase["reason"]}
    if result["independent"] and (result["independent"].get("local_motion_check") or {}).get("status") == "conflict":
        return result | {"reason": "conflicting_target_motion"}
    shift = None
    if phase["status"] == "misaligned":
        matrix = phase["transform"]["sampling_matrix_reference_to_moving"]
        shift = [matrix[0][2], matrix[1][2]]
        result["proposal_tool"] = "alignment_inspect"
    if shift is None:
        parent = width == height and width in (512, 1024)
        methods = ["hai", "minima"] if parent else ["minima", "roma"]
        fallback_failed = False
        for method in methods:
            # All optional tools read lossless working views of exactly the loaded source arrays.
            paths = (first, original)
            if method == "hai":
                paths = tuple(png("parent-" + role, image) for role, image in (("t1", a), ("t2", b)))
            context_paths = ()
            if method == "roma" and (origin := roma_context_origin(width, height, x, y)) is not None:
                cx, cy = origin
                context_paths = tuple(png("roma-context-" + role, image[cy:cy+h, cx:cx+w])
                                      for role, image in (("t1", a), ("t2", b)))
            row = run_fallback(method, paths, target, folder, context_paths)
            if context_paths:
                row.update(context_xywh=[*origin, EDGE, EDGE], context_paths=list(map(str, context_paths)))
            row["input_sha256"] = [digest(p.read_bytes()) for p in paths]
            result["attempts"].append(row)
            fallback_failed |= row["status"] in ("error", "timeout")
            if row["status"] == "accepted":
                if row.get("tool") != method:
                    return result | {"reason": "invalid_proposed_translation"}
                result["proposal_tool"] = method
                if method == "roma" and row.get("reason") == "roma_adjacent_context_translation":
                    result["roma_disjoint_context"] = True
                shift = [row.get("dx"), row.get("dy")]
                for key, value in zip(("dx", "dy"), shift):
                    if type(value) is float and not math.isfinite(value):
                        row[key] = repr(value)
                if any(type(v) not in (int, float) for v in shift):
                    return result | {"reason": "invalid_proposed_translation"}
                shift = [-v for v in shift]
                break
        if shift is None:
            reason = ("fallback_tool_execution_incomplete" if fallback_failed
                      else "bounded_tools_exhausted_without_supported_translation")
            return result | {"reason": reason}
    if any(type(v) is float and not math.isfinite(v) for v in shift):
        return result | {"reason": "invalid_proposed_translation"}
    if any(abs(v) > 24 for v in shift):
        return result | {"reason": "proposed_translation_outside_supported_bounds"}

    repaired, valid, used = sample_target(b, x, y, *shift)
    changed = any(used)
    second = png("target-t2-corrected", repaired) if changed else original
    result.update(proposed_sampling_t1_to_t2_xy=shift, sampling_t1_to_t2_xy=used,
                  forward_t2_to_t1_xy=[-v for v in used], repair_count=int(changed))
    attach(second, valid)
    result["strict_before"] = measurement(original, False)
    if (result["strict_before"]["inputs"] != expected(original)
            or hard_conflict(result["strict_before"], used)):
        return result | {"reason": "original_control_points_conflict_with_proposed_translation"}
    if not valid.all():
        # The rigid tool accepts fully supported inputs only. Transport its original
        # reciprocal measurements for diagnostics on the common support.
        before = result["independent"] or rigid_evidence.verify(first, original)
        result["independent_before"] = before
        radius = before.get("patch_size", rigid_evidence.PATCH) // 2
        residuals = []
        for point in before["anchors"]:
            cx, cy = point["x"], point["y"]
            support = valid[cy-radius:cy+radius, cx-radius:cx+radius]
            if support.shape == (2*radius, 2*radius) and support.all():
                residuals.append({"parent_xy": [x+cx, y+cy],
                                  "predicted_residual_xy": [point["dx"]-used[0], point["dy"]-used[1]]})
        result["supported_landmark_projections"] = residuals
        result["independent"] = None
        return result | {"reason": "partial_target_support"}
    if not verify(second):
        return result | {"reason": "independent_target_geometry_unverified"}
    return ready("verified_target_after_proposal")


def inspect_target(t1, t2, target_xywh, output_dir):
    """Run a bounded standalone M3 inspection. Only ready results with full support can enter detection."""
    base = Path(output_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix="m3-", dir=base))
    python = os.environ.get("RS_M3_PYTHON") or str(QUICK / "quality_registration/Scripts/python.exe")
    if not os.path.exists(python) and not os.environ.get("RS_M3_PYTHON"):
        python = sys.executable
    failed = dict(status="stopped", target_xywh=list(target_xywh), attempts=[], independent=None,
                  valid_pixels=0, total_pixels=EDGE**2, repair_count=0)
    receipt = folder / "geometry.json"
    try:
        for path in (t1, t2):
            check_source(Path(path))
        if len(target_xywh) != 4 or any(type(v) is not int for v in target_xywh):
            raise ValueError("target_xywh_requires_four_integers")
        argv = [python, "-B", str(Path(__file__).resolve()), "--worker", "--t1", str(Path(t1).resolve()),
                "--t2", str(Path(t2).resolve()), "--target", *map(str, target_xywh), "--output-dir", str(folder)]
        with (folder / "worker.log").open("wb") as log:
            proc = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, timeout=215, check=False)
        if proc.returncode or not receipt.exists():
            raise ValueError("geometry_runtime_failed_see_worker_log")
        result = json.loads(receipt.read_text(encoding="utf-8"))
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        result = failed | {"reason": str(exc)}
        write(receipt, result)
    return result | {"receipt_path": str(receipt)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t1", type=Path, required=True)
    parser.add_argument("--t2", type=Path, required=True)
    parser.add_argument("--target", nargs=4, type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        try:
            result = geometry(args.t1, args.t2, args.target, args.output_dir)
        except (OSError, ValueError, ImportError) as exc:
            result = dict(status="stopped", reason=f"{type(exc).__name__}: {exc}", attempts=[],
                          independent=None, target_xywh=args.target, valid_pixels=0,
                          total_pixels=EDGE**2, repair_count=0)
        write(args.output_dir / "geometry.json", result)
        return 0
    result = inspect_target(args.t1, args.t2, args.target, args.output_dir)
    print(json.dumps(result, ensure_ascii=True))
    return 0 if result["status"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
