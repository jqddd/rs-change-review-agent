"""Read-only OpenCV template matching to corroborate uncertain tile registration."""
import hashlib
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


# Fixed before evaluation. Search the entire opposite tile without a position prior.
PATCH = 48
CENTERS = (32, 96, 160, 224)
MIN_SCORE = 0.75
MIN_MARGIN = 0.10


def unique_match(image, patch):
    scores = cv2.matchTemplate(image, patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    if score < MIN_SCORE:
        return None
    scores[max(0, y-5):y+6, max(0, x-5):x+6] = -1
    margin = score - cv2.minMaxLoc(scores)[1]
    if margin < MIN_MARGIN:
        return None
    return x, y, score, margin


def local_peak(image, patch, x, y, tentative=False):
    height, width = patch.shape
    left, top = max(0, x-12), max(0, y-12)
    roi = image[top:y+height+12, left:x+width+12]
    scores = cv2.matchTemplate(roi, patch, cv2.TM_CCOEFF_NORMED)
    _, best, _, (ix, iy) = cv2.minMaxLoc(scores)
    gain = best - float(scores[y-top, x-left])
    dx, dy = left + ix - x, top + iy - y
    near_copy = best >= .99 or tentative
    if best < (.65 if tentative else .90) or gain < (.03 if near_copy else .10) or np.hypot(dx, dy) < 1.5:
        return None
    scores[max(0, iy-2):iy+3, max(0, ix-2):ix+3] = -1
    if best - cv2.minMaxLoc(scores)[1] < (.03 if near_copy else .08):
        return None
    return dx, dy, best, gain


def resampling_fit(source, target, x, y):
    # Verify the target against actual bilinear samples, preserving the 16x16 footprint.
    centers = ((x + 7.5 + u, y + 7.5 + v) for u in (-.5, 0, .5) for v in (-.5, 0, .5))
    scores = [float(cv2.matchTemplate(cv2.getRectSubPix(source, (16, 16), center),
                                      target, cv2.TM_CCOEFF_NORMED)[0, 0]) for center in centers]
    return max(scores)


def unique_exact_location(image, patch, x, y):
    left, top = max(0, x-12), max(0, y-12)
    roi = image[top:y+28, left:x+28]
    costs = cv2.matchTemplate(roi, patch, cv2.TM_SQDIFF)
    # OpenCV accumulates with float rounding; verify possible minima in integer pixel space.
    offsets = np.argwhere(costs <= 8)
    matches = [(left + int(ix), top + int(iy)) for iy, ix in offsets
               if np.array_equal(roi[iy:iy+16, ix:ix+16], patch)]
    return matches[0] if len(matches) == 1 else None


def local_motion(a, b):
    """Look for verifiable local translation even between the global control points."""
    found = []
    checked = 0
    for y in range(0, 241, 8):
        for x in range(0, 241, 8):
            patch = a[y:y+16, x:x+16]
            target = b[y:y+16, x:x+16]
            if np.array_equal(patch, target):
                continue
            # A uniquely repeated patch can establish an exact integer relocation even
            # where low contrast makes normalized correlation scores indistinguishable.
            if np.ptp(patch) >= 3 and np.count_nonzero(patch != target) >= 16:
                located = unique_exact_location(b, patch, x, y)
                if located is not None:
                    bx, by = located
                    if (np.hypot(bx-x, by-y) >= 1.5
                            and unique_exact_location(a, b[by:by+16, bx:bx+16], bx, by) == (x, y)):
                        point = dict(x=x, y=y, dx=bx-x, dy=by-y, exact=True)
                        return dict(status="conflict", method="reciprocal_local_motion_v1",
                                    searched_patches=checked + 1, matches=[point])
            if patch.std() < 2:
                continue
            checked += 1
            match = local_peak(b, patch, x, y)
            tentative = match is None
            if tentative:
                match = local_peak(b, patch, x, y, tentative=True)
            if match is None:
                continue
            dx, dy, score, gain = match
            bx, by = x + dx, y + dy
            other = b[by:by+16, bx:bx+16]
            reverse = local_peak(a, other, bx, by, tentative=True)
            if reverse is None or np.hypot(dx+reverse[0], dy+reverse[1]) > 1:
                continue
            point = dict(x=x, y=y, dx=dx, dy=dy, score=score, gain=gain, reverse_score=reverse[2])
            if tentative or reverse[2] < .90:
                point["resampling_correlation"] = resampling_fit(a, other, x, y)
                if point["resampling_correlation"] < .99:
                    continue
            neighbors = [p for p in found if np.hypot(p["x"]-x, p["y"]-y) <= 24
                         and np.hypot(p["dx"]-dx, p["dy"]-dy) <= 1]
            if neighbors or min(score, reverse[2]) >= .995:
                return dict(status="conflict", method="reciprocal_local_motion_v1",
                            searched_patches=checked, matches=neighbors[-1:] + [point])
            found.append(point)
    return dict(status="no_verified_displacement", method="reciprocal_local_motion_v1",
                searched_patches=checked, isolated_matches=len(found))


def inspect_local_motion(before, after):
    images = []
    for path in (before, after):
        with Image.open(path) as im:
            images.append(np.asarray(im.convert("L")))
    return local_motion(*images)


def verify(before, after):
    inputs = {}
    images = []
    for key, filename in (("before", before), ("after", after)):
        path = Path(filename)
        payload = path.read_bytes()
        with Image.open(BytesIO(payload)) as im:
            if (im.size != (256, 256) or im.mode != "RGB" or im.format not in {"PNG", "JPEG"}
                    or (im.format == "PNG" and payload[24:26] != bytes([8, 2]))
                    or "transparency" in im.info or any("nodata" in k.lower().replace("_", "") for k in im.info)):
                raise ValueError("Rigid evidence requires a fully valid 256x256 RGB uint8 PNG/JPEG pair")
            images.append(np.array(im.convert("L")))
        inputs[key] = {"path": str(path), "sha256": hashlib.sha256(payload).hexdigest()}
    a, b = images
    anchors = []
    result = dict(status="unknown", method="opencv_reciprocal_template_v1", opencv=cv2.__version__,
                  inputs=inputs, anchors=anchors)
    window = cv2.createHanningWindow((PATCH, PATCH), cv2.CV_32F)
    for cy in CENTERS:
        for cx in CENTERS:
            x, y = cx - PATCH//2, cy - PATCH//2
            patch = a[y:y+PATCH, x:x+PATCH]
            if patch.std() < 8:
                continue
            match = unique_match(b, patch)
            if match is None:
                continue
            bx, by, score, margin = match
            other = b[by:by+PATCH, bx:bx+PATCH]
            back = unique_match(a, other)
            if back is None or np.hypot(back[0]-x, back[1]-y) > 1 or other.std() < 8:
                continue
            # Refine the integer localizations for a subpixel corner-displacement check.
            delta, response = cv2.phaseCorrelate(patch.astype("float32"), other.astype("float32"), window)
            if not np.isfinite([*delta, response]).all() or response < .30 or np.hypot(*delta) > 1.5:
                continue
            anchors.append(dict(x=cx, y=cy, dx=bx-x+delta[0], dy=by-y+delta[1],
                                score=score, margin=margin, reverse_score=back[2], reverse_margin=back[3],
                                phase_response=response))
    if len(anchors) < 6:
        return dict(result, reason="fewer_than_six_reciprocal_landmarks")
    points = np.float32([[r["x"], r["y"]] for r in anchors])
    targets = points + np.float32([[r["dx"], r["dy"]] for r in anchors])
    matrix, mask = cv2.estimateAffinePartial2D(points, targets, method=cv2.RANSAC, ransacReprojThreshold=1)
    if matrix is None or mask is None:
        return dict(result, reason="rigid_fit_failed")
    supported = mask.ravel().astype(bool)
    selected = points[supported]
    quadrants = len({tuple(p >= 128) for p in selected})
    hull = cv2.contourArea(cv2.convexHull(selected)) / 65536
    residuals = np.linalg.norm(points @ matrix[:, :2].T + matrix[:, 2] - targets, axis=1)
    corners = np.float64([[0, 0], [0, 255], [255, 0], [255, 255]])
    shifts = np.linalg.norm(corners @ matrix[:, :2].T + matrix[:, 2] - corners, axis=1)
    result.update(inliers=int(supported.sum()), quadrants=quadrants, hull_fraction=hull,
                  residuals=residuals.tolist(), matrix=matrix.tolist(), corner_displacements=shifts.tolist())
    # Every accepted correspondence must agree. A contradictory local displacement vetoes delivery.
    if not supported.all() or quadrants != 4 or hull < .25 or np.max(residuals) > 1:
        return dict(result, reason="inconsistent_or_localized_landmarks")
    if shifts.max() <= 1 and np.linalg.norm(targets-points, axis=1).max() <= 1.5:
        result["local_motion_check"] = local_motion(a, b)
        if result["local_motion_check"]["status"] == "conflict":
            return dict(result, reason="conflicting_local_displacement")
        return dict(result, status="aligned", reason="distributed_identity_within_one_pixel")
    if shifts.min() >= 1.5:
        return dict(result, status="misaligned", reason="distributed_displacement")
    return dict(result, reason="outside_identity_tolerance")
