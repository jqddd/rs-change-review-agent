"""Compare four existing matchers on native 1024 image-only pairs."""

import argparse
import csv
from hashlib import file_digest
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DENSE = ROOT / "week3/多数据集配准评测/稠密匹配"
AROSICS = ROOT / "week3/发布准备/几何核验/AROSICS实测/配准/register.py"
HAI = ROOT / "week3/近期配准实测/HAI/experiment.py"
SIZE = 1024
OPTIONS = dict(roma=dict(coarse_res=336, upsample_res=512, symmetric=True, use_custom_corr=False),
               minima=dict(input_resize=None), hai=dict(coarse_edge=256, fine_tile_edge=256),
               arosics=dict(window=256, grid=128, min_reliability=60, max_shift=8))


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save(path, record):
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def module(tag, path):
    spec = importlib.util.spec_from_file_location(tag, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def read_images(case):
    images = []
    for phase in ("t1", "t2"):
        path = Path(case[phase])
        if digest(path) != case[phase + "_sha256"]:
            raise ValueError(f"Input hash mismatch: {path}")
        with Image.open(path) as image:
            if image.size != (SIZE, SIZE) or image.mode != "RGB":
                raise ValueError(f"Expected native 1024 RGB input: {path}")
            images.append(np.asarray(image))
    return images


def quadrants(t1):
    return len({(x >= SIZE/2, y >= SIZE/2) for x, y in t1})


def summarize(used_a, eligible_a, roi):
    x0, y0, x1, y1 = roi
    pts = np.asarray(used_a, dtype=float).reshape(-1, 2)
    regular = [point for point in pts if 0 <= point[0] < SIZE and 0 <= point[1] < SIZE]
    cells = {(int(x)//128, int(y)//128) for x, y in regular}
    target = [point for point in pts if x0 <= point[0] < x1 and y0 <= point[1] < y1]
    target_cells = {(int(x-x0)//128, int(y-y0)//128) for x, y in target}
    return dict(fit_points=len(pts), eligible_points=len(eligible_a), fit_quadrants=quadrants(pts),
                fit_cells128=len(cells), fit_target_points=len(target), fit_target_quadrants=len(target_cells))


def format_result(shift, reason, stats):
    x, y = (None, None) if shift is None else [float(v) for v in shift]
    return dict(status="rejected" if shift is None else "accepted", reason=reason, dx=x, dy=y,
                t2_to_t1=None if shift is None else [[1., 0., x], [0., 1., y], [0., 0., 1.]], **stats)


def model_pair(method):
    sys.path.insert(0, str(DENSE))
    dense = module("prior_dense_runner", DENSE / "run.py")
    if method == "minima":
        return dense.minima()
    from roma_model_loader import load_roma
    net, provenance = load_roma(OPTIONS[method], dense.source_at)

    def matcher(first, second):
        import cv2
        import torch

        with torch.inference_mode():
            warp, confidence = net.match(Image.fromarray(first), Image.fromarray(second), device=torch.device("cpu"))
        warp, confidence = warp[0].numpy(), confidence[0].numpy()
        assert warp.shape == (512, 1024, 4) and confidence.shape == (512, 1024)
        y, x = np.mgrid[8:512:16, 8:512:16]
        x, y = x.ravel(), y.ravel()
        t1 = (warp[y, x, :2] + 1) * 512 - .5
        t2 = (warp[y, x, 2:] + 1) * 512 - .5
        uv = ((t2+.5)/2-.5).reshape(-1, 1, 2)
        back = cv2.remap(warp[:, 512:, :2], uv, None, cv2.INTER_LINEAR)[:, 0]
        back_conf = cv2.remap(confidence[:, 512:], uv, None, cv2.INTER_LINEAR)[:, 0]
        conf = np.minimum(confidence[y, x], back_conf)
        cycle_px = np.linalg.norm((back+1)*512-.5-t1, axis=1)
        keep = (conf >= .5) & (cycle_px <= 1.5)
        return t1[keep], t2[keep], conf[keep], len(t1)

    return matcher, provenance | dict(working_grid=[512, 512], source_cycle_limit_px=1.5, min_confidence=.5)


def dense_estimate(matcher, images, masks, roi, out):
    a, b, conf, before = matcher(*images)
    mask = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    mask &= np.all((a >= 0) & (a < SIZE), axis=1) & np.all((b >= 0) & (b < SIZE-1), axis=1)
    x, y = np.floor(b[mask]).astype(int).T
    mask[mask] &= masks[1][y, x] & masks[1][y+1, x] & masks[1][y, x+1] & masks[1][y+1, x+1]
    a, b, conf = a[mask], b[mask], conf[mask]
    labels = a.astype(int)//128
    cells = np.unique(labels, axis=0)
    delta = a-b
    fit = len(a) >= 20 and len(cells) >= 4
    shift = np.median([np.median(delta[np.all(labels == cell, axis=1)], axis=0) for cell in cells], axis=0) if fit else None
    reason = "translation_candidate" if fit else "insufficient_distributed_matches"
    if shift is not None and np.max(np.abs(shift)) > 16:
        shift, reason = None, "translation_exceeds_16px"
    used = np.full(len(a), int(shift is not None))
    np.savetxt(out / "matches.csv", np.column_stack([a, b, conf, used]), delimiter=",", comments="",
               header="t1_x,t1_y,t2_x,t2_y,confidence,used_in_fit")
    stats = summarize(a[used != 0], a, roi)
    if shift is not None:
        stats["fit_disagreement_p50_p90_px"] = np.quantile(np.linalg.norm(delta-shift, axis=1), [.5, .9]).tolist()
    return format_result(shift, reason, stats | {"raw_matches": before})


def hai_estimate(runtime, images, masks, roi, out):
    import cv2

    implementation, matcher = runtime
    coarse = [cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA) for img in images]
    coarse_points = list(implementation.matches(matcher, *coarse, (0,0), (0,0), 4))
    guide = [point for point in coarse_points if implementation.accept(point, masks)]
    points, tiles = [], []
    if len(guide) >= implementation.MIN_POINTS:
        estimated = np.rint(np.median([np.subtract(p["t1_xy"], p["t2_xy"]) for p in guide], axis=0)).astype(int)
        for y in range(0, SIZE, 256):
            for x in range(0, SIZE, 256):
                b_x, b_y = np.clip(np.array([x,y])-estimated, 0, SIZE-256).tolist()
                a = images[0][y:y+256, x:x+256]
                b = images[1][b_y:b_y+256, b_x:b_x+256]
                found = list(implementation.matches(matcher, a, b, (x,y), (b_x,b_y), 1))
                tiles.append(dict(t1_origin=[x,y], t2_origin=[b_x,b_y], matches=len(found)))
                points.extend(found)
    uniq_a, uniq_b, eligible = set(), set(), []
    for point in sorted(points, key=lambda p:p["confidence"], reverse=True):
        if not implementation.accept(point, masks):
            continue
        a, b = (tuple(np.rint(point[k]).astype(int)) for k in ("t1_xy", "t2_xy"))
        if a in uniq_a or b in uniq_b:
            continue
        uniq_a.add(a)
        uniq_b.add(b)
        eligible.append(point)
    inliers = []
    shift = None
    if eligible:
        votes = np.array([np.subtract(p["t1_xy"], p["t2_xy"]) for p in eligible])
        center = np.median(votes, axis=0)
        keep = np.linalg.norm(votes-center, axis=1) <= implementation.MAX_RESIDUAL_PX
        inliers = [p for p, k in zip(eligible, keep) if k]
        if len(inliers) >= implementation.MIN_POINTS and quadrants([p["t1_xy"] for p in inliers]) >= 3:
            shift = np.median(votes[keep], axis=0)
    if shift is not None and np.max(np.abs(shift)) > 16:
        shift = None
    if shift is not None:
        for point in inliers:
            point["used_in_fit"] = True
    save(out / "matches.json", dict(coarse=coarse_points, native=points, tiles=tiles))
    used = inliers if shift is not None else []
    stats = summarize([p["t1_xy"] for p in used], eligible, roi)
    return format_result(shift, "translation_candidate" if shift is not None else "insufficient_distributed_hai_inliers",
                         stats | dict(coarse_matches=len(coarse_points), coarse_guide=len(guide),
                                      fine_tiles=len(tiles), fine_inliers=len(inliers)))


def arosics_estimate(implementation, images, masks, roi, out):
    from osgeo import gdal, osr

    system = osr.SpatialReference()
    system.ImportFromEPSG(3857)
    source_paths = [out / name for name in ("reference-input.tif", "moving-input.tif")]
    for path, rgb, valid in zip(source_paths, images, masks):
        raster = gdal.GetDriverByName("GTiff").Create(str(path), SIZE, SIZE, 3, gdal.GDT_Byte)
        raster.SetGeoTransform([1000,1,0,2000,0,-1])
        raster.SetProjection(system.ExportToWkt())
        raster.CreateMaskBand(gdal.GMF_PER_DATASET)
        raster.GetRasterBand(1).GetMaskBand().WriteArray(valid.astype(np.uint8)*255)
        for index in range(3):
            raster.GetRasterBand(index+1).WriteArray(rgb[:,:,index])
        raster = None
    native = out / "native"
    implementation.register(*source_paths, native, 128, 256, 8, "cubic", True, roi=roi)
    record = json.loads((native / "result.json").read_text(encoding="utf-8"))
    gcps = {tuple(p["xy"]) for p in record["used_gcps"]}
    points = []
    with (native / "tiepoints.csv").open(encoding="utf-8", newline="") as stream:
        for item in csv.DictReader(stream):
            xy = [float(item[k]) for k in ("X_IM", "Y_IM")]
            if tuple(xy) in gcps and item["OUTLIER"] == "False" and float(item["RELIABILITY"]) >= 60:
                delta = [float(item[k]) for k in ("X_SHIFT_PX", "Y_SHIFT_PX")]
                if max(map(abs, delta)) <= 8:
                    points.append(dict(t1_xy=np.add(xy, delta).tolist(), t2_xy=xy, correction_xy=delta,
                                       reliability=float(item["RELIABILITY"])))
    passes = len(points) >= 5 and quadrants([p["t1_xy"] for p in points]) >= 3
    shift = np.median([p["correction_xy"] for p in points], axis=0) if passes else None
    for point in points:
        point["used_in_fit"] = passes
    save(out / "matches.json", points)
    used = points if passes else []
    stats = summarize([p["t1_xy"] for p in used], points, roi)
    return format_result(shift, "translation_candidate" if passes else "insufficient_distributed_native_gcps",
                         stats | dict(upstream_gcps=len(gcps), native_mode="local" if len(gcps)>=5 else
                                      "global_fallback" if gcps else "none", native_receipt="native/result.json"))


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=OPTIONS)
    args = parser.parse_args()
    method = args.method
    if method in ("roma", "minima", "hai"):
        import cv2
        import torch
        cv2.setNumThreads(1)
        torch.set_num_threads(4 if method == "roma" else 2)
        torch.set_float32_matmul_precision("highest")
    if method in ("roma", "minima"):
        runtime, provenance = model_pair(method)
        estimate = dense_estimate
    elif method == "hai":
        impl = module("hai_512", HAI)
        runtime, provenance = (impl, impl.model()), impl.provenance()
        estimate = hai_estimate
    else:
        runtime, provenance = module("arosics_512", AROSICS), {"upstream": "AROSICS 1.14.0"}
        estimate = arosics_estimate
    manifest = HERE / "输入.json"
    root = HERE / "运行" / method
    root.mkdir(parents=True, exist_ok=False)
    cases = json.loads(manifest.read_text(encoding="utf-8"))["cases"]
    save(root / "provenance.json", dict(provenance=provenance, settings=OPTIONS[method], manifest_sha256=digest(manifest)))
    rows = []
    for index, case in enumerate(cases):
        a, b = read_images(case)
        runs = [(case["id"], [a,b], [np.ones((SIZE,SIZE),dtype=bool)]*2, False)]
        if index == 0:
            synth = np.zeros_like(a)
            synth[:-5,7:] = a[5:,:-7]
            support = np.zeros((SIZE,SIZE), dtype=bool)
            support[:-5,7:] = True
            runs.insert(0, ("known-plus7-minus5", [a,synth], [np.ones((SIZE,SIZE),dtype=bool),support], True))
        for identifier, pair, masks, is_control in runs:
            folder = root / identifier
            folder.mkdir()
            begin = perf_counter()
            try:
                row = estimate(runtime, pair, masks, case["window_xyxy"], folder)
            except Exception as exc:
                row = dict(status="error", reason=f"{type(exc).__name__}: {exc}", dx=None, dy=None, t2_to_t1=None)
            row.update(id=identifier, dataset=case["dataset"], name=method, roi_xyxy=case["window_xyxy"],
                       t1_sha256=case["t1_sha256"], t2_sha256=None if is_control else case["t2_sha256"],
                       seconds=perf_counter()-begin)
            if is_control:
                error = None if row["dx"] is None else float(np.hypot(row["dx"] + 7, row["dy"] - 5))
                row.update(control_injected_xy=[7,-5], known_error_px=error, direction_check=error is not None and error <= .75)
            else:
                rows.append(row)
            save(folder / "result.json", row)
            print(identifier, row["status"], row["dx"], row["dy"], row.get("fit_target_points"), row["reason"], flush=True)
    with (root / "results.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
