"""Raw phase evidence and the original Scene C rigid landmark contract."""
import cv2
import numpy as np

VERSION = "scene_m3_corner_ncc_2"
CORNERS = np.array([[0., 0.], [255., 0.], [255., 255.], [0., 255.]])


def _phase(a, b):
    window = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    shift, response = cv2.phaseCorrelate(a.copy(), b.copy(), window)
    if not np.isfinite([*shift, response]).all():
        return dict(dx=0., dy=0., response=0.)
    return dict(dx=shift[0], dy=shift[1], response=response)


def phase_evidence(a: np.ndarray, b: np.ndarray) -> dict:
    """Phase is an independent warning signal, never sufficient for verification."""
    a, b = (im - cv2.GaussianBlur(im, (0, 0), 3) for im in (a, b))
    whole = _phase(a, b)
    tiles = []
    for y in range(0, 256, 64):
        for x in range(0, 256, 64):
            p, q = a[y:y+64, x:x+64], b[y:y+64, x:x+64]
            if min(p.std(), q.std()) >= 3:
                tiles.append(dict(x=x+32, y=y+32, **_phase(p, q)))
    trusted = [t for t in tiles if t["response"] >= .45]
    status, reason = "unknown", "insufficient_phase_support"
    if trusted:
        shifts = np.array([[t["dx"], t["dy"]] for t in trusted])
        lengths = np.linalg.norm(shifts, axis=1)
        delta = np.linalg.norm(shifts[:, None] - shifts[None, :], axis=2)
        votes = (delta <= .8).sum(axis=1)
        moving = (lengths > 1.25) & ((votes >= 2) | (np.array([t["response"] for t in trusted]) >= .75))
        if moving.any():
            if (lengths <= .85).any() or (delta[moving][:, moving] > 2).any():
                status, reason = "refused", "conflicting_local_displacement"
            elif votes[moving].max() >= 3:
                status, reason = "misaligned", "coherent_phase_displacement"
            else:
                status, reason = "refused", "localized_phase_displacement"
        elif (lengths <= .85).sum() >= 4:
            status, reason = "aligned", "near_zero_local_phase"
    if whole["response"] >= .40 and np.hypot(whole["dx"], whole["dy"]) > 1.25:
        if status == "aligned":
            status, reason = "refused", "conflicting_local_displacement"
        elif status == "unknown":
            status, reason = "misaligned", "global_phase_displacement"
    return dict(method="phase", implementation=VERSION, status=status, reason=reason,
                global_phase=whole, tiles=tiles,
                local_motion_check={"status": "conflict" if status == "refused" else status})


def _match(a, b, x, y):
    # Fixed anchors, no preference for zero displacement. Reject ambiguous, clipped
    # and poorly textured matches before fitting any spatial model.
    r, s = 13, 16
    patch = a[y-r:y+r+1, x-r:x+r+1]
    if patch.std() < 3:
        return None
    left, top = max(0, x-r-s), max(0, y-r-s)
    score = cv2.matchTemplate(b[top:y+r+s+1, left:x+r+s+1], patch, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (u, v) = cv2.minMaxLoc(score)
    if peak < .78 or not (0 < u < score.shape[1]-1 and 0 < v < score.shape[0]-1):
        return None
    local = score[v-1:v+2, u-1:u+2].copy()
    score[max(0, v-3):v+4, max(0, u-3):u+4] = -1
    if peak - score.max() < .09:
        return None
    # Parabolic interpolation on each axis. Reject flat extrema.
    lo = np.array([local[1, 0], local[0, 1]], dtype=float)
    hi = np.array([local[1, 2], local[2, 1]], dtype=float)
    curvature = 2*peak - lo - hi
    if curvature.min() < .018:
        return None
    integer = np.array([left+u+r, top+v+r])
    exact = np.array_equal(patch, b[integer[1]-r:integer[1]+r+1, integer[0]-r:integer[0]+r+1])
    return integer, integer if exact else integer + .5*(hi-lo)/curvature, peak


def _anchors(a, b):
    # Choose a distinct, two-dimensional feature in each cell using T1 alone.
    strength = cv2.cornerMinEigenVal(a, blockSize=5)
    for top in range(20, 236, 18):
        for left in range(20, 236, 18):
            _, _, _, (u, v) = cv2.minMaxLoc(strength[top+3:top+15, left+3:left+15])
            x, y = left+3+u, top+3+v
            match = _match(a, b, x, y)
            if match is None:
                continue
            center, forward, score = match
            reverse = _match(b, a, *center)
            if reverse is None:
                continue
            delta = forward - [x, y]
            error = np.linalg.norm(delta + reverse[1] - center)
            if error <= .45:
                yield dict(x=x, y=y, dx=float(delta[0]), dy=float(delta[1]),
                           ncc=min(score, reverse[2]), roundtrip=float(error))


def _support(points):
    return (len(np.unique(points >= 128, axis=0)),
            cv2.contourArea(cv2.convexHull(points.astype(np.float32))) / 65536)


def _repeating(image):
    # A regular lattice may yield unique peaks inside +/-16 but identical
    # solutions one or more periods away. Check a wider central field as well.
    score = cv2.matchTemplate(image, image[64:192, 64:192], cv2.TM_CCOEFF_NORMED)
    score[60:69, 60:69] = -1
    return score.max() >= .98


def rigid_evidence(a: np.ndarray, b: np.ndarray) -> dict:
    return fit_landmarks(a, b, list(_anchors(a, b)))


def fit_landmarks(a: np.ndarray, b: np.ndarray, anchors: list[dict]) -> dict:
    """All reliable correspondences participate, including contradictory ones."""
    result = dict(method="opencv_reciprocal_template_v1", implementation=VERSION,
                  status="unknown", reason="insufficient_reciprocal_landmarks",
                  anchors=anchors, local_motion_check={"status": "unknown"})
    if len(anchors) < 6:
        return result
    src = np.array([[p["x"], p["y"]] for p in anchors], dtype=float)
    offsets = np.array([[p["dx"], p["dy"]] for p in anchors])
    dst = src + offsets
    qa, ha = _support(src)
    qb, hb = _support(dst)
    # Least squares rigid fit with no scale. Never remove discordant landmarks
    # in order to pass the all-inlier test.
    u, _, vt = np.linalg.svd((src-src.mean(0)).T @ (dst-dst.mean(0)))
    rot = u @ np.diag([1., np.sign(np.linalg.det(u @ vt))]) @ vt
    if np.all(offsets == offsets[0]):
        rot = np.eye(2)
    translation = dst.mean(0) - src.mean(0) @ rot
    residuals = np.linalg.norm(src @ rot + translation - dst, axis=1)
    corners = np.linalg.norm(CORNERS @ rot + translation - CORNERS, axis=1)
    result.update(quadrants=min(qa, qb), hull_fraction=min(ha, hb), hulls=[ha, hb],
                  residuals=residuals.tolist(), inliers=int((residuals <= 1).sum()),
                  corner_displacements=corners.tolist(), translation=translation.tolist(),
                  rotation_degrees=float(np.degrees(np.arctan2(rot[0, 1], rot[0, 0]))))
    if residuals.max() > 1:
        result.update(reason="inconsistent_or_localized_landmarks", local_motion_check={"status": "conflict"})
    elif min(qa, qb) < 4 or min(ha, hb) < .25:
        result.update(reason="insufficient_spatial_coverage")
    elif corners.min() > 1 or np.linalg.norm(offsets.mean(0)) > 1:
        result.update(status="misaligned", reason="distributed_rigid_displacement")
    elif corners.max() > 1 or np.linalg.norm(offsets, axis=1).max() > 1.5:
        result.update(reason="identity_tolerance_exceeded", local_motion_check={"status": "conflict"})
    elif _repeating(a) or _repeating(b):
        result.update(reason="ambiguous_periodic_pattern")
    else:
        result.update(status="aligned", reason="distributed_identity_within_one_pixel",
                      local_motion_check={"status": "no_verified_displacement"})
    return result
