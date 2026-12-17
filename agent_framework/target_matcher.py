"""Run a frozen, optional local matching adapter once in its own process."""
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("RS_M3_STUDY_ROOT", REPO.parent)).resolve()
DENSE = ROOT / "week3/多数据集配准评测/稠密匹配"
LARGE = ROOT / "week3/大图链路评测/配准/run.py"
HAI = ROOT / "week3/近期配准实测/HAI/experiment.py"
ROMA = ROOT / "week3/近期配准实测/RoMa"
PINS = {
    DENSE / "run.py": "98d6a5745b1e7e85c6d4f567c6506269367519178df7273424e7da5ecd35f967",
    DENSE / "roma_model_loader.py": "e42f6b07eeb2b0e9cf8c6ec25678b182c978ad6471f4d16efb8a8575c60f0d20",
    ROMA / "run.py": "aa4b07edca5b37a38a64fe875584b612bf804be85921ceed8f5c502a10c1ba5a",
    LARGE: "1ca44798bfff5f82c6ffb9116ffa8652dc6268e2fdba1196c56b90e6b4629b30",
    HAI: "d1a137437aea4623337e5241c8a8eca16df871acc7b71494f93ae931d18b47b0",
}
ROMA_LEGACY_LIMIT = 16
ROMA_CONTEXT_LIMIT = 24
ROMA_CONTEXT_AGREEMENT = 1
HAI_WEIGHTS = {"superpoint_v1.pth": "52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e",
               "superglue_outdoor.pth": "2f5f5e9bb3febf07b69df633c4c3ff7a17f8af26a023aae2b9303d22339195bd"}


def check(path):
    if sha256(path.read_bytes()).hexdigest() != PINS[path]:
        raise ValueError(f"frozen adapter differs: {path}")


def load(path):
    check(path)
    spec = importlib.util.spec_from_file_location("frozen_" + path.parent.name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_inputs(method, paths, target):
    import numpy as np
    from PIL import Image

    if method not in ("minima", "roma", "hai"):
        raise ValueError("unsupported_matching_method")
    if len(paths) != 2:
        raise ValueError("matching_requires_two_images")
    if len(target) != 4 or any(type(v) is not int for v in target):
        raise ValueError("target_xywh_requires_four_integers")
    x, y, w, h = target
    if min(x, y) < 0 or (w, h) != (256, 256):
        raise ValueError("target_xywh_requires_nonnegative_origin_and_256_square")

    images = []
    for path in paths:
        with Path(path).open("rb") as stream:
            header = stream.read(26)
            stream.seek(0)
            with Image.open(stream) as image:
                if (image.format not in ("PNG", "JPEG") or image.mode != "RGB"
                        or getattr(image, "n_frames", 1) != 1 or "transparency" in image.info
                        or image.getexif().get(274, 1) != 1
                        or (image.format == "PNG" and header[24:26] != bytes((8, 2)))):
                    raise ValueError("matching_requires_single_frame_uint8_RGB_PNG_or_JPEG")
                sizes = ((512, 512), (1024, 1024)) if method == "hai" else ((256, 256),)
                if image.size not in sizes:
                    raise ValueError("hai_requires_native_512_or_1024_square_parent" if method == "hai"
                                     else "dense_matching_requires_native_256_square_tiles")
                if method == "hai" and (x + w > image.width or y + h > image.height):
                    raise ValueError("hai_target_outside_native_parent")
                images.append(np.array(image))
    if images[0].shape != images[1].shape:
        raise ValueError("hai_requires_matching_parent_dimensions")
    # Dense matchers interpret only tile pixels. The target origin is in the parent grid.
    return images


def roma_context(matcher, paths, target):
    import cv2
    import numpy as np

    t1, t2, confidence, raw = matcher(*load_inputs("roma", paths, target))
    keep = np.isfinite(confidence) & np.isfinite(t1).all(axis=1) & np.isfinite(t2).all(axis=1)
    keep &= (t1 >= 0).all(axis=1) & (t1 < 256).all(axis=1) & (t2 >= 0).all(axis=1) & (t2 < 255).all(axis=1)
    first, second = t1[keep], t2[keep]
    cells = first.astype(int) // 32
    occupied = np.unique(cells, axis=0)
    quadrants = len(np.unique(first >= 128, axis=0))
    hull = cv2.contourArea(cv2.convexHull(first)) / 256**2 if len(first) >= 3 else 0
    result = dict(raw_count=raw, usable_matches=len(first), support_cells=len(occupied),
                  quadrants=quadrants, support_hull_fraction=hull,
                  input_sha256=[sha256(Path(p).read_bytes()).hexdigest() for p in paths])
    if len(first) < 20 or len(occupied) < 4 or quadrants != 4 or hull < .25:
        return result | {"status": "rejected", "reason": "roma_context_insufficient_support"}
    delta = first - second
    translation = np.median([np.median(delta[(cells == cell).all(axis=1)], axis=0)
                             for cell in occupied], axis=0)
    disagreement = np.quantile(np.linalg.norm(delta - translation, axis=1), [.5, .9]).tolist()
    result.update(dx=float(translation[0]), dy=float(translation[1]), fit_disagreement_px=disagreement)
    if disagreement[1] > 1.5:
        return result | {"status": "rejected", "reason": "roma_context_inconsistent_translation"}
    return result | {"status": "measured", "reason": "roma_context_translation"}


def estimate(method, paths, target, out, context_paths=()):
    quick = REPO / "work/scene-c-quickstart"
    dependencies = [quick / "scene_tinycd/Lib/site-packages", quick / "pair_grid/Lib/site-packages",
                    quick / "change_review/Lib/site-packages",
                    ROMA / "upstream/deps", ROOT / "week2/交付复验/匹配候选/lib",
                    ROOT / "week2/交付复验/SChanger/env/Lib/site-packages"]
    sys.path.extend(str(p) for p in dependencies if p.is_dir())
    sys.path.insert(0, str(DENSE))
    images = load_inputs(method, paths, target)
    import cv2
    import numpy as np
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if method in ("minima", "roma"):
        if method == "roma":
            check(DENSE / "roma_model_loader.py")
            check(ROMA / "run.py")
        dense = load(DENSE / "run.py")
        matcher, provenance = getattr(dense, method)()
        row = dense.evaluate(matcher, dict(name=method, id="target"), images, out)
        if method == "roma" and row["reason"] == "translation_exceeds_16px":
            target_shift = [row["estimated_dx"], row["estimated_dy"]]
            if max(map(abs, target_shift)) > ROMA_CONTEXT_LIMIT:
                row["reason"] = "translation_exceeds_24px"
            elif not context_paths:
                row["reason"] = "roma_context_unavailable"
            else:
                context = roma_context(matcher, context_paths, target)
                row["context"] = context
                if context["status"] != "measured":
                    row["reason"] = context["reason"]
                else:
                    shift = [context["dx"], context["dy"]]
                    distance = float(np.linalg.norm(np.array(shift) - target_shift))
                    context["target_agreement_px"] = distance
                    if max(map(abs, shift)) > ROMA_CONTEXT_LIMIT or distance > ROMA_CONTEXT_AGREEMENT:
                        row["reason"] = "roma_context_disagrees_with_target"
                    else:
                        row.update(status="accepted", reason="roma_adjacent_context_translation",
                                   dx=shift[0], dy=shift[1])
        return row | {"tool": method, "provenance": provenance}
    impl = load(HAI)
    provenance = impl.provenance()
    if provenance["weights"] != HAI_WEIGHTS or provenance["sources"] != {
            "hai_sfm": "657ef40d571f4ad607de0b0a8688f0cd9b39f7bb",
            "superglue": "ddcf11f42e7e0732a0c4607648f9448ea8d73590"}:
        raise ValueError("HAI deployment differs from frozen sources or weights")
    model = impl.model()
    masks = [np.ones(im.shape[:2], dtype=bool) for im in images]
    x, y, w, h = target
    roi = [x, y, x+w, y+h]
    if images[0].shape[:2] == (1024, 1024):
        row = load(LARGE).hai_estimate((impl, model), images, masks, roi, out)
    else:
        # Use the same coarse and native tile match operations as the published 512 adapter.
        coarse = [cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA) for im in images]
        guide = [p for p in impl.matches(model, *coarse, (0, 0), (0, 0), 2) if impl.accept(p, masks)]
        matches = []
        if len(guide) >= impl.MIN_POINTS:
            for a in impl.proposed_tiles(guide, "t1_xy"):
                for b in impl.proposed_tiles(guide, "t2_xy"):
                    matches.extend(impl.matches(model, impl.patch(images[0], a), impl.patch(images[1], b), a, b, 1))
        shift, fit = impl.fit(matches, masks)
        impl.save(out / "matches.json", matches)
        row = {"status": "accepted" if shift is not None else "rejected", "fit": fit}
        if shift is not None:
            row.update(dx=float(shift[0]), dy=float(shift[1]))
    return row | {"tool": method, "provenance": provenance}


if __name__ == "__main__":
    method, *values = sys.argv[1:]
    out = Path(values[-1])
    try:
        row = estimate(method, values[:2], list(map(int, values[2:6])), out, values[6:-1])
    except Exception as exc:
        row = {"tool": method, "status": "error", "reason": f"{type(exc).__name__}: {exc}"}
    (out / "proposal.json").write_text(json.dumps(row, allow_nan=False), encoding="utf-8")
