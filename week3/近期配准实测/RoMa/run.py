"""Run official RoMa Outdoor and export a conservative translation experiment."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import ColorInterp
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCES = ROOT / "week2/交付复验/匿名图像对应/RoMa"
FROZEN = ROOT / "week3/发布准备/几何核验/AROSICS实测/配准"
INPUTS = {"fotbcd-230-512", "fotbcd-429-512", "fotbcd-431-512"}
WEIGHTS = {"roma_outdoor.pth": "c7a45c80d41ad788a63c641d1b686d7cb3f297f40097c6f4e75039889e5cc8ba",
           "dinov2_vitl14_pretrain.pth": "d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428"}
SETTINGS = dict(coarse_res=336, upsample_res=512, symmetric=True, use_custom_corr=False)
CONTROL_MOTION = (7, -5)
RUNTIME = dict(torch=torch.__version__, numpy=np.__version__, opencv=cv2.__version__,
               rasterio=rasterio.__version__, source_commit="77f8d68803526dcddfd9b7a46bc76125bdc25f15")


def digest(path):
    with path.open("rb") as file:
        value = sha256()
        while block := file.read(8 * 1024 * 1024):
            value.update(block)
    return value.hexdigest()


def model():
    head = subprocess.check_output(["git", "-C", str(SOURCES), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(SOURCES), "status", "--porcelain", "--untracked-files=all"],
                                     text=True).strip()
    if head != RUNTIME["source_commit"] or status:
        raise RuntimeError("Expected the clean, pinned official RoMa checkout")
    sys.path.insert(0, str(SOURCES))
    from romatch import roma_outdoor

    def read_weights(name):
        path = HERE / "upstream" / name
        if digest(path) != WEIGHTS[name]:
            raise RuntimeError(f"Unexpected weight digest: {path}")
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)

    return roma_outdoor(device=torch.device("cpu"), weights=read_weights("roma_outdoor.pth"),
                        dinov2_weights=read_weights("dinov2_vitl14_pretrain.pth"), **SETTINGS).eval()


def read_source(case):
    paths = [FROZEN / item["path"] for item in case["inputs"]]
    hashes = [digest(path) for path in paths]
    if hashes != [item["sha256"] for item in case["inputs"]]:
        raise RuntimeError(f"Unexpected image digest: {case['id']}")
    with rasterio.open(paths[0]) as a, rasterio.open(paths[1]) as b:
        if (a.shape, a.crs, a.transform) != (b.shape, b.crs, b.transform) or a.shape != (512, 512):
            raise RuntimeError(f"Unexpected reference/moving grid: {case['id']}")
        return (a.read().transpose(1, 2, 0), b.read().transpose(1, 2, 0), a.dataset_mask() == 255,
                b.dataset_mask() == 255, a.profile, hashes)


def translate(rgb, valid, delta):
    height, width = rgb.shape[:2]
    transform = np.float64([[1, 0, delta[0]], [0, 1, delta[1]]])
    corrected = cv2.warpAffine(rgb, transform, (width, height), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(valid.astype(np.float32), transform, (width, height), flags=cv2.INTER_LINEAR) >= 1 - 1e-6
    corrected[~mask] = 0
    return corrected, mask


@torch.inference_mode()
def correspondences(net, a, b, a_mask, b_mask):
    warp, certainty = net.match(Image.fromarray(a), Image.fromarray(b), device=torch.device("cpu"))
    height, width = a.shape[:2]
    assert warp.shape == (1, height, width * 2, 4) and certainty.shape == (1, height, width * 2)
    warp, certainty = warp[0].cpu().numpy(), certainty[0].cpu().numpy()
    assert np.isfinite(warp).all() and np.isfinite(certainty).all()
    y, x = np.mgrid[8:height:16, 8:width:16]
    y, x = y.ravel(), x.ravel()
    t1 = np.column_stack((x, y)).astype(np.float32)
    t2 = (warp[y, x, 2:] + 1) * np.float32([width / 2, height / 2]) - 0.5

    def sample(field):
        return cv2.remap(np.ascontiguousarray(field), t2.reshape(-1, 1, 2), None, cv2.INTER_LINEAR)[:, 0]

    t1_back = (sample(warp[:, width:, :2]) + 1) * np.float32([width / 2, height / 2]) - 0.5
    cycle = np.linalg.norm(t1_back - t1, axis=1)
    cf, cb = certainty[y, x], sample(certainty[:, width:])
    inside = ((t2[:, 0] >= 0) & (t2[:, 0] < width - 1) & (t2[:, 1] >= 0) & (t2[:, 1] < height - 1))
    # Use unrounded support, independent of OpenCV's interpolation-table quantization.
    col, row = np.floor(t2[inside]).astype(int).T
    supported = np.zeros(len(t1), dtype=bool)
    supported[inside] = b_mask[row, col] & b_mask[row + 1, col] & b_mask[row, col + 1] & b_mask[row + 1, col + 1]
    eligible = (cf >= 0.5) & (cb >= 0.5) & (cycle <= 1.5) & a_mask[y, x] & supported
    return t1, t2, cf, cb, cycle, eligible


def evaluate(net, case, run, control=False):
    a, b, a_mask, b_mask, profile, hashes = read_source(case)
    name = "control-431-plus7-minus5" if control else case["id"]
    out = run / name
    out.mkdir(parents=True, exist_ok=False)
    if control:
        b, b_mask = translate(a, a_mask, CONTROL_MOTION)
        Image.fromarray(np.dstack((b, b_mask.astype(np.uint8) * 255))).save(out / "B-fixture.png")
        hashes[1] = None
    begin = perf_counter()
    t1, t2, cf, cb, cycle, eligible = correspondences(net, a, b, a_mask, b_mask)
    elapsed = perf_counter() - begin
    cell = (t1.astype(int) // 64)
    cells = np.unique(cell[eligible], axis=0)
    delta = t1 - t2
    cell_estimates = [np.median(delta[eligible & np.all(cell == group, axis=1)], axis=0) for group in cells]
    used = eligible if int(eligible.sum()) >= 20 and len(cells) >= 4 else np.zeros(len(eligible), dtype=bool)
    with (out / "matches.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("t1_x", "t1_y", "t2_x", "t2_y", "confidence_forward", "confidence_backward",
                         "cycle_error_px", "used_in_fit"))
        writer.writerows((*pa, *pb, f, r, error, int(fit)) for pa, pb, f, r, error, fit
                         in zip(t1, t2, cf, cb, cycle, used))
    x0, y0, x1, y1 = case["target_roi_xyxy"]
    roi = np.s_[y0:y1, x0:x1]
    target_support = (t1[:, 0] >= x0) & (t1[:, 0] < x1) & (t1[:, 1] >= y0) & (t1[:, 1] < y1)
    record = dict(id=name, reference_sha256=hashes[0], moving_sha256=hashes[1], runtime=RUNTIME, settings=SETTINGS,
                  weights=WEIGHTS, status="insufficient_support", roi_xyxy=case["target_roi_xyxy"], seconds=elapsed,
                  matches_total=len(t1), eligibility_count=int(eligible.sum()), used_count=int(used.sum()),
                  used_target_count=int((used & target_support).sum()),
                  observed_support_cells=[dict(cell_xy=c.tolist(), correction_xy=d.tolist())
                                          for c, d in zip(cells, cell_estimates)],
                  fit_gate=dict(min_certainty_both=0.5, max_cycle_px=1.5, min_matches=20, min_cells=4),
                  original_common_valid_roi=int(np.count_nonzero((a_mask & b_mask)[roi])))
    if used.any():
        shift = np.median(cell_estimates, axis=0)
        error = np.linalg.norm(delta[used] - shift, axis=1)
        corrected, moved_mask = translate(b, b_mask, shift)
        valid = a_mask & moved_mask
        rgba = np.dstack((corrected, valid.astype(np.uint8) * 255))
        with rasterio.open(out / "corrected-reference-grid.tif", "w", **(profile | {"count": 4})) as dataset:
            dataset.write(rgba.transpose(2, 0, 1))
            dataset.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha)
        Image.fromarray(a[roi]).save(out / "A.png")
        Image.fromarray(corrected[roi]).save(out / "B-corrected.png")
        Image.fromarray(rgba[roi][:, :, 3]).save(out / "valid.png")
        matrix = np.eye(3)
        matrix[:2, 2] = shift
        used_t1 = t1[used]
        hull_area = cv2.contourArea(cv2.convexHull(used_t1))
        record.update(status="registered_candidate", t2_to_t1=matrix.tolist(),
                      t1_to_t2=np.linalg.inv(matrix).tolist(), fit_disagreement_px=np.quantile(error, [0.5, 0.9]).tolist(),
                      fitted_t1_hull_fraction=hull_area/(512*512),
                      corrected_common_valid_roi=int(np.count_nonzero(valid[roi])),
                      before_after_common_valid_roi=int(np.count_nonzero((valid & b_mask)[roi])))
    if control:
        expected = -np.array(CONTROL_MOTION)
        control_error = float(np.linalg.norm(shift - expected)) if used.any() else None
        record.update(control_injected_xy=CONTROL_MOTION, control_error_px=control_error,
                      control_pass=control_error is not None and control_error <= 0.75)
    record["sha256"] = {path.name: digest(path) for path in sorted(out.iterdir())}
    (out / "result.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(name, record["status"], record["used_count"], record.get("t2_to_t1"), round(elapsed, 2), flush=True)
    return record


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    cases = {item["id"]: item for item in json.loads((FROZEN / "输入.json").read_text(encoding="utf-8"))["cases"]
             if item["id"] in INPUTS}
    assert set(cases) == INPUTS
    args.out.mkdir(parents=True, exist_ok=False)
    net = model()
    control = evaluate(net, cases["fotbcd-431-512"], args.out, control=True)
    if not control["control_pass"]:
        raise RuntimeError(f"Control shift failed: {control['control_error_px']}")
    for name in sorted(cases):
        evaluate(net, cases[name], args.out)


if __name__ == "__main__":
    main()
