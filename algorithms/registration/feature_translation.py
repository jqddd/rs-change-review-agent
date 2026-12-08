"""Cross-date translation check using reciprocal local feature matches."""
import cv2
import numpy as np
from PIL import Image


def inspect_feature_translation(before, after):
    """Look for independently distributed feature matches with a common shift."""
    detector = cv2.SIFT_create(nfeatures=600, contrastThreshold=.015)

    def features(path):
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("L"))
        return detector.detectAndCompute(pixels, None)

    corners_a, desc_a = features(before)
    corners_b, desc_b = features(after)
    result = {"status": "unknown", "method": "reciprocal_sift_translation",
              "reason": "insufficient_distinctive_matches", "inliers": 0}
    if desc_a is None or desc_b is None or min(len(desc_a), len(desc_b)) < 2:
        return result

    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def distinct(source, target):
        return {pair[0].queryIdx: pair[0].trainIdx for pair in matcher.knnMatch(source, target, k=2)
                if len(pair) == 2 and pair[0].distance < .75 * pair[1].distance}

    forward = distinct(desc_a, desc_b)
    backward = distinct(desc_b, desc_a)
    reciprocal = [(i, j) for i, j in forward.items() if backward.get(j) == i]
    result["reciprocal_matches"] = len(reciprocal)
    if len(reciprocal) < 8:
        return result
    a = np.asarray([corners_a[i].pt for i, _ in reciprocal])
    b = np.asarray([corners_b[j].pt for _, j in reciprocal])
    offsets = b-a
    support = np.linalg.norm(offsets[:, None]-offsets[None, :], axis=2) <= 1.25
    strongest = support.sum(axis=1).argmax()
    shift = np.median(offsets[support[strongest]], axis=0)
    residual = np.linalg.norm(offsets-shift, axis=1)
    inliers = residual <= 1.25
    good = a[inliers]
    quadrants = np.unique(np.floor(good / 128).astype(int), axis=0)
    result.update(inliers=int(inliers.sum()), quadrants=len(quadrants),
                  estimated_shift_reference_to_moving_px=shift.tolist())
    if len(good) < max(8, .55*len(reciprocal)) or len(quadrants) < 3 or (np.ptp(good, axis=0) < 72).any():
        result["reason"] = "shift_lacks_spatially_distributed_support"
        return result
    norm = float(np.linalg.norm(shift))
    if norm > 24:
        result.update(status="refused", reason="feature_displacement_exceeds_limit")
    elif norm <= .5:
        result.update(status="aligned", reason="near_zero_feature_displacement")
    elif norm >= 1.5 and float(np.median(residual[inliers])) < .75:
        result.update(status="misaligned", reason="spatially_distributed_features_agree")
    else:
        result["reason"] = "feature_displacement_ambiguous"
    return result
