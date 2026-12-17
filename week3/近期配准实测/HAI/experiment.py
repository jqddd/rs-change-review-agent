"""Apply HAI-SFM-style native tile matching to frozen aerial orthophoto pairs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image
import rasterio
import torch

HERE = Path(__file__).resolve().parent
SUPERGLUE = HERE / "upstream-superglue"
HAI = HERE / "upstream-hai"
CASES = {"fotbcd-230-512", "fotbcd-429-512", "fotbcd-431-512"}
CONFIDENCE = 0.5
MIN_POINTS = 6
TILE_EDGE = 256
MAX_RESIDUAL_PX = 2.0


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_inputs(manifest):
    for case in json.loads(manifest.read_text(encoding="utf-8"))["cases"]:
        if case["id"] not in CASES:
            continue
        inputs = [{**entry, "path": str((manifest.parent / entry["path"]).resolve())} for entry in case["inputs"]]
        if any(digest(entry["path"]) != entry["sha256"] for entry in inputs):
            raise ValueError(f"Frozen input changed for {case['id']}")
        images, valid, profiles = [], [], []
        for entry in inputs:
            with rasterio.open(entry["path"]) as source:
                images.append(np.moveaxis(source.read((1, 2, 3)), 0, -1))
                valid.append(source.read_masks((1, 2, 3)).all(axis=0))
                profiles.append(source.profile)
        if ([image.shape for image in images] != [(512, 512, 3)] * 2 or
                any(profiles[0][key] != profiles[1][key] for key in ("transform", "crs"))):
            raise ValueError(f"{case['id']} does not have the frozen common 512 grid")
        yield case, inputs, images, valid, profiles[0]


def provenance():
    sources = {}
    for name, repo in (("hai_sfm", HAI), ("superglue", SUPERGLUE)):
        sources[name] = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        if subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip():
            raise ValueError(f"{name} checkout changed")
    weights = SUPERGLUE / "models/weights"
    return dict(sources=sources, weights={name: digest(weights / name)
                for name in ("superpoint_v1.pth", "superglue_outdoor.pth")},
                cv2_version=cv2.__version__, torch_version=str(torch.__version__),
                torch_device="cpu", script_sha256=digest(__file__))


def model():
    sys.path.insert(0, str(SUPERGLUE))
    from models.matching import Matching

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    return Matching({"superpoint": {"nms_radius": 4, "keypoint_threshold": .005, "max_keypoints": 1024},
                     "superglue": {"weights": "outdoor", "sinkhorn_iterations": 20, "match_threshold": .2}}).eval()


@torch.inference_mode()
def matches(matcher, a, b, origin_a, origin_b, scale):
    gray = [cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255 for rgb in (a, b)]
    result = matcher({"image0": torch.from_numpy(gray[0])[None, None],
                      "image1": torch.from_numpy(gray[1])[None, None]})
    result = {key: value[0].numpy() for key, value in result.items()}
    point_mappings = result["matches0"]
    for i, j in enumerate(point_mappings):
        if j >= 0:
            a_xy = (result["keypoints0"][i] + .5) * scale - .5 + origin_a
            b_xy = (result["keypoints1"][j] + .5) * scale - .5 + origin_b
            yield dict(t1_xy=a_xy.tolist(), t2_xy=b_xy.tolist(),
                       confidence=float(result["matching_scores0"][i]),
                       tile_t1_xy=list(origin_a), tile_t2_xy=list(origin_b),
                       reciprocal=bool(result["matches1"][j] == i))


def accept(point, valid):
    if not point["reciprocal"] or point["confidence"] <= CONFIDENCE:
        return False
    for key, mask in zip(("t1_xy", "t2_xy"), valid):
        x, y = np.rint(point[key]).astype(int)
        if not (0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x]):
            return False
    return True


def proposed_tiles(points, role):
    xy = np.asarray([point[role] for point in points])
    left, top = xy.min(axis=0)
    right, bottom = xy.max(axis=0)
    return [(x, y) for y in (0, TILE_EDGE) for x in (0, TILE_EDGE)
            if x <= right and x + TILE_EDGE > left and y <= bottom and y + TILE_EDGE > top]


def fit(points, valid):
    points.sort(key=lambda item: item["confidence"], reverse=True)
    seen_a, seen_b, eligible = set(), set(), []
    for point in points:
        point.update(used_for_fit=False, reason="missing_or_low_confidence_support")
        if not accept(point, valid):
            continue
        a, b = (tuple(np.rint(point[key]).astype(int)) for key in ("t1_xy", "t2_xy"))
        if a in seen_a or b in seen_b:
            point["reason"] = "duplicate_keypoint"
            continue
        seen_a.add(a)
        seen_b.add(b)
        eligible.append(point)
    if not eligible:
        return None, dict(eligible=0, inliers=0, quadrants=0)
    delta = np.asarray([np.subtract(row["t1_xy"], row["t2_xy"]) for row in eligible])
    median = np.median(delta, axis=0)
    inlier = np.linalg.norm(delta - median, axis=1) <= MAX_RESIDUAL_PX
    kept = [point for point, keep in zip(eligible, inlier) if keep]
    quadrants = {(point["t1_xy"][0] >= TILE_EDGE, point["t1_xy"][1] >= TILE_EDGE) for point in kept}
    passed = len(kept) >= MIN_POINTS and len(quadrants) >= 3
    for point, keep in zip(eligible, inlier):
        point["used_for_fit"] = bool(keep and passed)
        point["reason"] = ("fit" if passed else "insufficient_distributed_inliers") if keep else "translation_outlier"
    fitted = np.median(delta[inlier], axis=0) if kept else None
    details = dict(eligible=len(eligible), inliers=len(kept), quadrants=len(quadrants),
                   initial_delta_xy=median.tolist(),
                   converged_delta_xy=fitted.tolist() if fitted is not None else None)
    return fitted if passed else None, details


def warp(image, valid, delta):
    height, width = image.shape[:2]
    forward = np.eye(3)
    forward[:2, 2] = delta
    warped = cv2.warpAffine(image, forward[:2], (width, height), flags=cv2.INTER_LINEAR)
    support = cv2.warpAffine(valid.astype(np.float32), forward[:2], (width, height), flags=cv2.INTER_LINEAR)
    return warped, support >= 1 - 1e-6, forward


def patch(image, xy):
    x, y = xy
    return image[y:y + TILE_EDGE, x:x + TILE_EDGE]


def compare_case(folder, matcher, images, valid, inputs, profile, roi, known=None):
    start = time.perf_counter()
    folder.mkdir()
    a, b = images
    coarse_images = [cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA) for image in images]
    coarse = list(matches(matcher, *coarse_images, (0, 0), (0, 0), 2))
    guide = [point for point in coarse if accept(point, valid)]
    points, pairs = [], []
    if len(guide) >= MIN_POINTS:
        tile_a, tile_b = (proposed_tiles(guide, key) for key in ("t1_xy", "t2_xy"))
        for xy_a in tile_a:
            for xy_b in tile_b:
                found = list(matches(matcher, patch(a, xy_a), patch(b, xy_b), xy_a, xy_b, 1))
                pairs.append(dict(t1_tile_xy=xy_a, t2_tile_xy=xy_b, matches=len(found)))
                points.extend(found)
    delta, stats = fit(points, valid)
    save(folder / "coarse-correspondences.json", {"points": coarse, "guide_points": len(guide)})
    save(folder / "correspondences.json", {"points": points, "candidate_tile_pairs": pairs})
    x0, y0, x1, y1 = roi
    Image.fromarray(a[y0:y1, x0:x1]).save(folder / "A.png")
    artifacts = ["A.png", "coarse-correspondences.json", "correspondences.json"]
    transform = None
    roi_valid = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    full_valid = 0
    if delta is not None:
        corrected, support, transform = warp(b, valid[1], delta)
        support &= valid[0]
        corrected[~support] = 0
        full_valid = int(support.sum())
        roi_valid = support[y0:y1, x0:x1]
        checked = corrected[y0:y1, x0:x1]
        Image.fromarray(checked).save(folder / "B-corrected.png")
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
            with rasterio.open(folder / "corrected-512.tif", "w", **profile) as dest:
                dest.write(np.moveaxis(corrected, -1, 0))
                dest.write_mask(support)
        artifacts += ["B-corrected.png", "corrected-512.tif"]
    Image.fromarray(roi_valid.astype(np.uint8) * 255).save(folder / "valid.png")
    artifacts.append("valid.png")
    row = dict(status="candidate" if transform is not None else "insufficient_evidence",
               target_roi_xyxy=roi, inputs=inputs, coarse_matches=len(coarse), coarse_guide_points=len(guide),
               fine_candidate_pairs=len(pairs), fine_matches=len(points), fit=stats,
               corrected_shift_xy=delta.tolist() if transform is not None else None,
               matrix_t2_to_t1=transform.tolist() if transform is not None else None,
               matrix_t1_to_t2=np.linalg.inv(transform).tolist() if transform is not None else None,
               valid_parent_pixels=full_valid, valid_target_pixels=int(roi_valid.sum()),
               target_pixels=roi_valid.size, known_t2_content_motion_xy=known,
               elapsed_seconds=round(time.perf_counter()-start, 3),
               artifacts={name: digest(folder / name) for name in artifacts})
    if known:
        assert delta is not None and np.linalg.norm(delta + known) <= .5, "Known shift not recovered"
        row["known_direction_error_px"] = float(np.linalg.norm(delta + known))
        row["known_mean_rgb_abs_error_on_valid"] = float(np.abs(
            checked[roi_valid].astype(int) - a[y0:y1, x0:x1][roi_valid].astype(int)).mean())
    save(folder / "result.json", row)
    return row


def smoke(manifest, root):
    for case, _inputs, images, _valid, _profile in read_inputs(manifest):
        folder = root / case["id"]
        source = folder / "input"
        source.mkdir(parents=True)
        for name, image in zip(("phaseA.png", "phaseB.png"), images):
            Image.fromarray(image).save(source / name)
        command = [sys.executable, str(HAI / "main.py"), "--config", "t-ba", "--rotation", "rotated",
                   "--superglue_path", str(SUPERGLUE), "--disk_path", ".", "--image_dir", "input"]
        with (folder / "stdout.log").open("wb") as log:
            proc = subprocess.run(command, cwd=folder, stdout=log, stderr=subprocess.STDOUT, timeout=180, check=False)
        save(folder / "command.json", {"argv": command, "returncode": proc.returncode})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--author-smoke", action="store_true")
    args = parser.parse_args()
    manifest, root = args.manifest.resolve(strict=True), args.output.resolve()
    if not root.is_relative_to(HERE):
        raise ValueError("Keep outputs in the experiment directory")
    root.mkdir()
    source = provenance()
    save(root / "provenance.json", {**source, "input_manifest_sha256": digest(manifest),
         "experiment": "author_cli_unmodified" if args.author_smoke else "hai_style_native_tiles_official_superglue",
         "coarse_edge": 256, "tile_edge": TILE_EDGE, "confidence_gt": CONFIDENCE,
         "max_residual_px": MAX_RESIDUAL_PX, "min_fit_points": MIN_POINTS, "min_occupied_quadrants": 3,
         "coordinates": "zero-based original 512 pixel centers; x right and y down",
         "independent_landmarks_seen": False})
    if args.author_smoke:
        smoke(manifest, root)
        return
    matcher = model()
    results = {}
    cases = list(read_inputs(manifest))
    case, inputs, images, valid, profile = next(entry for entry in cases if entry[0]["id"] == "fotbcd-431-512")
    known = [7, -5]
    moving, moving_valid, _transform = warp(images[0], valid[0], known)
    results["control-fotbcd-431-plus7-minus5"] = compare_case(
        root / "control-fotbcd-431-plus7-minus5", matcher, [images[0], moving],
        [valid[0], moving_valid], [inputs[0]], profile, case["target_roi_xyxy"], known)
    for case, inputs, images, valid, profile in cases:
        results[case["id"]] = compare_case(root / case["id"], matcher, images,
                                         valid, inputs, profile, case["target_roi_xyxy"])
    save(root / "summary.json", results)
    paths = sorted(path for path in root.rglob("*") if path.is_file())
    save(root / "seal.json", {path.relative_to(root).as_posix(): digest(path) for path in paths})


if __name__ == "__main__":
    main()
