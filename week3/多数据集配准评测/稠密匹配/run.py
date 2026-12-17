"""Match only the authorized RGB input manifest. Emit T2-to-T1 translations."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ROMA = ROOT / "week3/近期配准实测/RoMa"
MINIMA = HERE / "upstream/minima"
LIGHTGLUE = MINIMA / "third_party/LightGlue"
CONTROL = ROMA / "结果/control-431-plus7-minus5/A.png"
HUB = HERE / "upstream/torch_hub"
MINIMA_LIGHT = HERE / "upstream/minima_lightglue.pth"
SUPERPOINT = HUB / "checkpoints/superpoint_v1.pth"
MINIMA_SHA = "bd981be2f5e8cdab120bb0380d132bf7d2ec20cd61499f92f283660bf2f5b126"
SUPERPOINT_SHA = "52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e"
ROMA_OPTIONS = dict(coarse_res=224, upsample_res=256, symmetric=True, use_custom_corr=False)
GEOMETRY = dict(cell_size_px=32, min_matches=20, min_cells=4, max_translation_px=16)


def digest(path):
    with path.open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    value = sha256()
    while chunk := stream.read(8 * 1024 * 1024):
        value.update(chunk)
    return value.hexdigest()


def source_at(path, commit):
    version = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    diff = subprocess.check_output(["git", "-C", str(path), "status", "--porcelain"], text=True).strip()
    if version != commit or diff:
        raise RuntimeError(f"Expected clean upstream {commit} at {path}")


def roma():
    # Import the existing frozen RoMa provenance and verified constructor inputs.
    from roma_model_loader import load_roma

    net, provenance = load_roma(ROMA_OPTIONS, source_at)

    @torch.inference_mode()
    def matches(a, b):
        warp, certainty = net.match(Image.fromarray(a), Image.fromarray(b), device=torch.device("cpu"))
        assert warp.shape == (1, 256, 512, 4) and certainty.shape == (1, 256, 512)
        warp, certainty = warp[0].numpy(), certainty[0].numpy()
        y, x = np.mgrid[4:256:8, 4:256:8]
        y, x = y.ravel(), x.ravel()
        t1 = np.column_stack((x, y)).astype(np.float32)
        t2 = (warp[y, x, 2:] + 1) * 128 - 0.5
        cv_points = t2.reshape(-1, 1, 2)
        back = cv2.remap(warp[:, 256:, :2], cv_points, None, cv2.INTER_LINEAR)[:, 0]
        back_conf = cv2.remap(certainty[:, 256:], cv_points, None, cv2.INTER_LINEAR)[:, 0]
        conf = np.minimum(certainty[y, x], back_conf)
        cycle = np.linalg.norm((back + 1) * 128 - 0.5 - t1, axis=1)
        keep = (conf >= 0.5) & (cycle <= 1.5)
        return t1[keep], t2[keep], conf[keep], len(x)

    return matches, provenance | {"settings": ROMA_OPTIONS, "minimum_bidirectional_confidence": 0.5, "cycle_px": 1.5}


def minima():
    source_at(MINIMA, "796e7721174f9f829b79b3702bf8c2ae9a3d447a")
    source_at(LIGHTGLUE, "edb2b838efb2ecfe3f88097c5fad9887d95aedad")
    if digest(MINIMA_LIGHT) != MINIMA_SHA or digest(SUPERPOINT) != SUPERPOINT_SHA:
        raise RuntimeError("Unexpected MINIMA-LG or SuperPoint weight digest")
    torch.hub.set_dir(str(HUB))
    sys.path.insert(0, str(LIGHTGLUE))
    from lightglue import LightGlue, SuperPoint

    extractor = SuperPoint(descriptor_dim=256, nms_radius=4, max_num_keypoints=2048,
                           detection_threshold=0.0005, remove_borders=4).eval()
    matcher = LightGlue(features=None, weights=None, input_dim=256, descriptor_dim=256, add_scale_ori=False,
                        n_layers=9, num_heads=4,
                        flash=False, mp=False, depth_confidence=0.95, width_confidence=0.99,
                        filter_threshold=0.1).eval()
    raw = torch.load(MINIMA_LIGHT, weights_only=True, map_location="cpu")
    for i in range(9):
        for layer in ("self_attn", "cross_attn"):
            raw = {key.replace(f"{layer}.{i}", f"transformers.{i}.{layer}"): value for key, value in raw.items()}
    # The current submodule registers an analytic, nonlearned early-stop buffer.
    raw.setdefault("confidence_thresholds", matcher.confidence_thresholds.clone())
    incompatible = matcher.load_state_dict(raw, strict=True)
    assert not incompatible.missing_keys and not incompatible.unexpected_keys

    @torch.inference_mode()
    def matches(a, b):
        def features(rgb):
            image = torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1).float() / 255
            return extractor.extract(image, resize=None)

        left, right = features(a), features(b)
        result = matcher({"image0": left, "image1": right})
        pairs = result["matches"][0]
        return (left["keypoints"][0, pairs[:, 0]].numpy(), right["keypoints"][0, pairs[:, 1]].numpy(),
                result["scores"][0].numpy(), len(left["keypoints"][0]))

    return matches, dict(minima_sha256=MINIMA_SHA, superpoint_sha256=SUPERPOINT_SHA,
                         minima_commit="796e7721174f9f829b79b3702bf8c2ae9a3d447a",
                         lightglue_commit="edb2b838efb2ecfe3f88097c5fad9887d95aedad",
                         strict_weight_load=True, derived_buffer="confidence_thresholds",
                         input_resize=None, filter_threshold=0.1)


def image(path, expected=None):
    if expected is not None and digest(path) != expected:
        raise RuntimeError(f"Input hash mismatch: {path}")
    with Image.open(path) as rgb:
        if rgb.mode != "RGB" or rgb.size != (256, 256):
            raise RuntimeError(f"Expected native 256x256 RGB: {path}")
        return np.asarray(rgb)


def evaluate(matches, case, arrays, output, mask=None):
    begin = perf_counter()
    a, b = arrays
    t1, t2, conf, raw_count = matches(a, b)
    keep = np.isfinite(conf) & np.isfinite(t1).all(axis=1) & np.isfinite(t2).all(axis=1)
    keep &= (t1 >= 0).all(axis=1) & (t1 < 256).all(axis=1) & (t2 >= 0).all(axis=1) & (t2 < 255).all(axis=1)
    if mask is not None:
        x, y = np.floor(t2[keep]).astype(int).T
        keep[keep] &= mask[y, x] & mask[y + 1, x] & mask[y, x + 1] & mask[y + 1, x + 1]
    a_xy, b_xy = t1[keep], t2[keep]
    cells = a_xy.astype(int) // GEOMETRY["cell_size_px"]
    occupied = np.unique(cells, axis=0)
    c = case | dict(status="rejected", reason="insufficient_support", dx=None, dy=None, raw_count=raw_count,
                    usable_matches=len(a_xy), support_cells=len(occupied), t2_to_t1=None)
    if len(a_xy) >= GEOMETRY["min_matches"] and len(occupied) >= GEOMETRY["min_cells"]:
        delta = a_xy - b_xy
        shift = np.median([np.median(delta[np.all(cells == cell, axis=1)], axis=0) for cell in occupied], axis=0)
        dx, dy = map(float, shift)
        c["support_hull_fraction"] = cv2.contourArea(cv2.convexHull(a_xy)) / (256 * 256)
        c["fit_disagreement_px"] = np.quantile(np.linalg.norm(delta - shift, axis=1), [0.5, 0.9]).tolist()
        if max(abs(dx), abs(dy)) > GEOMETRY["max_translation_px"]:
            c.update(reason="translation_exceeds_16px", estimated_dx=dx, estimated_dy=dy)
        else:
            matrix = np.array([[1., 0., dx], [0., 1., dy]])
            fixed = cv2.warpAffine(b, matrix, (256, 256), flags=cv2.INTER_LINEAR)
            source_mask = np.ones((256, 256), dtype=np.float32) if mask is None else mask.astype(np.float32)
            valid = cv2.warpAffine(source_mask, matrix, (256, 256), flags=cv2.INTER_LINEAR) >= 1 - 1e-6
            fixed[~valid] = 0
            dest = output / "assets" / case["name"] / sha256(case["id"].encode()).hexdigest()[:20]
            dest.mkdir(parents=True, exist_ok=False)
            paths = [dest / filename for filename in ("corrected.png", "valid.png", "matches.csv")]
            Image.fromarray(fixed).save(paths[0])
            Image.fromarray(valid.astype(np.uint8) * 255).save(paths[1])
            points = np.column_stack((a_xy, b_xy, conf[keep]))
            np.savetxt(paths[2], points, delimiter=",", header="t1_x,t1_y,t2_x,t2_y,confidence", comments="")
            c.update(status="accepted", reason="translation_candidate", dx=dx, dy=dy,
                     t2_to_t1=matrix.tolist()+[[0., 0., 1.]], valid_pixels=int(valid.sum()),
                     before_after_common_valid_pixels=int((valid & source_mask.astype(bool)).sum()),
                     corrected_png=str(paths[0].resolve()), valid_png=str(paths[1].resolve()),
                     matches_csv=str(paths[2].resolve()), sha256={p.name:digest(p) for p in paths})
    return c | dict(seconds=perf_counter() - begin)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("roma", "minima"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / f"{args.name}.jsonl"
    if target.exists():
        raise FileExistsError(target)
    matching, provenance = {"roma": roma, "minima": minima}[args.name]()
    a = image(CONTROL)
    affine = np.float32([[1, 0, 7], [0, 1, -5]])
    b = cv2.warpAffine(a, affine, (256, 256), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(np.ones((256, 256), dtype=np.float32), affine, (256, 256)) == 1
    control = evaluate(matching, dict(id="known-plus7-minus5", name=args.name), (a,b), args.output, mask=mask)
    err = None if control["dx"] is None else float(np.hypot(control["dx"] + 7, control["dy"] - 5))
    if err is None or err > 0.75:
        raise RuntimeError(f"Direction control failed: {control}")
    provenance.update(control=control, known_shift_error_px=err, control_source_sha256=digest(CONTROL),
                      torch=torch.__version__, cpu_threads=args.threads, geometry=GEOMETRY)
    if args.inputs is not None:
        provenance["manifest_sha256"] = digest(args.inputs)
    (args.output / f"{args.name}-provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"{args.name} control passed: {err:.4f} px", flush=True)
    if args.inputs is None:
        return
    contract = json.loads(args.inputs.read_text(encoding="utf-8-sig"))
    assert contract["schema_version"] == 1 and len({r["id"] for r in contract["cases"]}) == len(contract["cases"])
    assert digest(args.inputs) == provenance["manifest_sha256"]
    with target.open("x", encoding="utf-8", buffering=1) as stream:
        for index, item in enumerate(contract["cases"], start=1):
            row = {key:item[key] for key in ("id", "dataset", "t1_sha256", "t2_sha256")}
            row["name"] = args.name
            try:
                refs = [image(Path(item[key]), item[key+"_sha256"]) for key in ("t1", "t2")]
                row = evaluate(matching, row, refs, args.output)
            except Exception as exc:
                row.update(status="error", reason=f"{type(exc).__name__}: {exc}", dx=None, dy=None, t2_to_t1=None)
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            print(index, row["id"], row["status"], row.get("seconds", row.get("reason")), flush=True)


if __name__ == "__main__":
    main()
