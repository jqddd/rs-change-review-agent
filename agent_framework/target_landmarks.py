"""Independent target-window measurements. Candidate transforms never enter the matcher."""
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path
from statistics import median

METHOD = "opencv_target_corners_reciprocal_v1"
PATCH = 32


def coverage(anchors):
    """Four-quadrant support and the convex hull area in target pixel coordinates."""
    points = sorted({(p["x"], p["y"]) for p in anchors})
    quadrants = len({(x >= 128, y >= 128) for x, y in points})

    def half(points):
        boundary = []
        for x, y in points:
            while len(boundary) >= 2:
                (a, b), (c, d) = boundary[-2:]
                if (c-a)*(y-b) > (d-b)*(x-a):
                    break
                boundary.pop()
            boundary.append((x, y))
        return boundary[:-1]

    hull = half(points) + half(reversed(points))
    area = sum(a*d-b*c for (a,b), (c,d) in zip(hull, hull[1:]+hull[:1]))
    return quadrants, abs(area) / (2 * 256**2)


def measured_identity(anchors):
    import numpy as np

    quadrants, hull = coverage(anchors)
    metrics = dict(quadrants=quadrants, hull_fraction=hull)
    if len(anchors) < 6 or quadrants != 4 or hull < .25:
        return False, metrics
    xy = np.array([[p["x"], p["y"]] for p in anchors], dtype=float)
    delta = np.array([[p["dx"], p["dy"]] for p in anchors], dtype=float)
    # Fit one similarity displacement to ALL retained controls, without rejecting outliers.
    def design(points):
        x, y = points.T
        one, zero = np.ones_like(x), np.zeros_like(x)
        return np.stack([np.column_stack([x, -y, one, zero]),
                         np.column_stack([y, x, zero, one])], axis=1).reshape(-1, 4)

    fit = np.linalg.lstsq(design(xy), delta.ravel(), rcond=None)[0]
    residuals = np.linalg.norm((design(xy) @ fit).reshape(-1, 2) - delta, axis=1)
    corners = np.array([[0, 0], [0, 255], [255, 0], [255, 255]])
    shifts = np.linalg.norm((design(corners) @ fit).reshape(-1, 2), axis=1)
    metrics.update(residuals=residuals.tolist(), corner_displacements=shifts.tolist())
    return bool(max(shifts) <= 1 and max(residuals) <= 1 and
                np.linalg.norm(delta, axis=1).max() <= 1.5), metrics


def comparison(before, after):
    previous = {(a["x"], a["y"]): math.hypot(a["dx"], a["dy"]) for a in before}
    common = [a for a in after if (a["x"], a["y"]) in previous]
    pairs = [{"x": a["x"], "y": a["y"], "before_px": previous[a["x"], a["y"]],
              "after_px": math.hypot(a["dx"], a["dy"])} for a in common]
    quadrants, hull = coverage(common)
    gain = median(p["before_px"]-p["after_px"] for p in pairs) if pairs else None
    result = dict(pairs=pairs, quadrants=quadrants, hull_fraction=hull, median_gain_px=gain)
    return result | {"improved": paired_support(result) and gain >= .25
                     and all(p["after_px"] <= p["before_px"] + .25 for p in pairs)}


def paired_support(comparison):
    return (len(comparison["pairs"]) >= 6 and comparison["quadrants"] == 4
            and comparison["hull_fraction"] >= .25)


def measure(first, second):
    import cv2
    import numpy as np
    from PIL import Image
    from algorithms.quality_registration_mcp import rigid_evidence as rigid

    inputs, images = {}, []
    for role, path in (("before", first), ("after", second)):
        payload = Path(path).read_bytes()
        inputs[role] = {"path": str(path), "sha256": sha256(payload).hexdigest()}
        with Image.open(BytesIO(payload)) as image:
            images.append(np.array(image.convert("L")))
    a, b = images
    if a.shape != (256, 256) or b.shape != a.shape:
        raise ValueError("target_measurement_requires_256_square")
    radius = PATCH // 2
    window = cv2.createHanningWindow((PATCH, PATCH), cv2.CV_32F)
    anchors, selected = [], []
    # Choose corners from T1 alone and repeat exactly this selection on every comparison.
    for top in range(0, 256, 64):
        for left in range(0, 256, 64):
            roi = a[top:top+64, left:left+64]
            corners = cv2.goodFeaturesToTrack(roi, 12, .05, radius, blockSize=5)
            if corners is None:
                continue
            count = 0
            for u, v in corners.reshape(-1, 2):
                cx, cy = left + int(u), top + int(v)
                if (not (radius <= cx <= 256-radius and radius <= cy <= 256-radius)
                        or any(math.hypot(cx-x, cy-y) < PATCH for x, y in selected)):
                    continue
                selected.append((cx, cy))
                count += 1
                x, y = cx-radius, cy-radius
                patch = a[y:y+PATCH, x:x+PATCH]
                match = rigid.unique_match(b, patch) if patch.std() >= 8 else None
                if match:
                    bx, by, score, margin = match
                    other = b[by:by+PATCH, bx:bx+PATCH]
                    back = rigid.unique_match(a, other) if other.std() >= 8 else None
                    if back and math.hypot(back[0]-x, back[1]-y) <= 1:
                        shift, response = cv2.phaseCorrelate(patch.astype("float32"), other.astype("float32"), window)
                        if (np.isfinite([*shift, response]).all() and response >= .30
                                and math.hypot(*shift) <= 1.5):
                            anchors.append(dict(x=cx, y=cy, integer_dx=bx-x, integer_dy=by-y,
                                                dx=bx-x+shift[0], dy=by-y+shift[1], score=score,
                                                margin=margin, reverse_score=back[2], reverse_margin=back[3],
                                                return_error_px=math.hypot(back[0]-x, back[1]-y),
                                                phase_response=response))
                if count == 3:
                    break
    ok, metrics = measured_identity(anchors)
    motion = rigid.local_motion(a, b) if ok else None
    ready = ok and motion["status"] == "no_verified_displacement"
    return dict(method=METHOD, status="aligned" if ready else "unknown",
                reason="distributed_target_identity" if ready else "target_identity_unverified",
                opencv=cv2.__version__, inputs=inputs, selected_t1_xy=selected, patch_size=PATCH,
                anchors=anchors, local_motion_check=motion, **metrics)
