"""Run unchanged AiTLAS BANDON networks offline against a frozen manifest."""

import argparse
import ast
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch
import torchvision
from torchvision.transforms import v2


HERE = Path(__file__).resolve().parent
ASSETS = HERE / "资料"
SOURCE = ASSETS / "aitlas-2.0.2" / "aitlas"
CONFIG_COMMIT = "6a917b6fe3f2af9431b03612862b565640b82d4b"
MANIFEST_SHA = "d026a7c836f4426dd801ef754ba1ae9dc489254ca9c068d31d9896343939fd09"
TRANSFORM_SHA = "7d06e2faad1d5daac3d3567a2167197bdb3007102be044d0a52df8719cb89d1d"
PRESETS = {
    "BIT": (
        "bit", "BITModel", "pretrained_imagenet1K",
        "b2f632a86b72edf164f98b3878ef0d8ec3982444eec00a8134c817f3c22680ca",
        "fdb91412cc6e9fbc54d52fc6a76f79d197006ba1c2a1e9b7f9a7b5571a6bd88a",
    ),
    "ChangeFormerV6": (
        "changeformer_v6", "ChangeFormerV6Model", "scratch",
        "81b030b8ad023d3a0dd880d22f15c15fb1fbb7f72999497a4f229769d9f9176a",
        "ba16ce606cfeaf9ecf1833f04806ebde907f705b0209610ad9baf21b11045b61",
    ),
}


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_bytes(path, expected_sha):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return data


def construct_model(name):
    module, cls, regime, weight_sha, source_sha = PRESETS[name]
    path = SOURCE / "models" / f"{module}.py"
    tree = ast.parse(verified_bytes(path, source_sha), filename=str(path))
    # Omit the training and plotting wrapper. The inference class and its
    # dependencies execute directly from the verified upstream source.
    tree.body = [
        node for node in tree.body
        if not (isinstance(node, ast.ImportFrom) and node.module == "base.change_detection")
        and not (isinstance(node, ast.ClassDef) and node.name == name)
    ]
    namespace = {"__name__": module}
    exec(compile(tree, str(path), "exec"), namespace)
    # BIT's initialization can fetch ImageNet weights. The published complete
    # state below strictly replaces every persistent parameter and buffer.
    model = namespace[cls](pretrained=False) if name == "BIT" else namespace[cls]()
    weight = ASSETS / f"{name.lower()}.pth.tar"
    if sha256_file(weight) != weight_sha:
        raise ValueError(f"SHA-256 mismatch: {weight}")
    checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), weight_sha, source_sha, regime, checkpoint["epoch"]


def transforms():
    path = SOURCE / "transforms" / "segmentation.py"
    tree = ast.parse(verified_bytes(path, TRANSFORM_SHA), filename=str(path))
    needed = {"MinMaxNormTranspose", "ResizeToTensor", "Transpose", "ResizePerChannelToTensor"}
    tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in needed]
    # These transforms only use the upstream base's no-op constructor.
    namespace = {"BaseTransforms": object, "np": np, "torch": torch, "v2": v2}
    exec(compile(tree, str(path), "exec"), namespace)
    return (
        v2.Compose([namespace["MinMaxNormTranspose"](), namespace["ResizeToTensor"]()]),
        v2.Compose([namespace["Transpose"](), namespace["ResizePerChannelToTensor"]()]),
    )


def score_case(case, input_root, output, model, image_transform, target_transform):
    inputs = {}
    for key in ("t1", "t2", "gt"):
        data = verified_bytes(input_root / case[key], case["sha256"][key])
        with Image.open(BytesIO(data)) as image:
            inputs[key] = np.asarray(image)
    encoding = case["encoding"]
    label = inputs["gt"]
    allowed = {encoding["unchanged"], encoding["change"]}
    if encoding["ignore"] is not None:
        allowed.add(encoding["ignore"])
    if not set(np.unique(label)).issubset(allowed):
        raise ValueError(f"Unexpected label values for {case['id']}")
    channels = np.stack([label == encoding["unchanged"], label == encoding["change"]], axis=-1)
    target = target_transform(channels.astype(np.float32)).numpy()
    truth = target[1] >= 0.5
    if encoding["ignore"] is None:
        valid = np.ones_like(truth)
    else:
        valid_native = (label != encoding["ignore"])[..., None].astype(np.float32)
        valid = target_transform(valid_native).numpy()[0] >= 1 - 1e-6
    t1 = image_transform(inputs["t1"])[None]
    t2 = image_transform(inputs["t2"])[None]
    start = perf_counter()
    logits = model(t1, t2)
    seconds = perf_counter() - start
    if logits.shape != (1, 2, 256, 256) or not bool(torch.isfinite(logits).all()):
        raise ValueError(f"Invalid logits for {case['id']}: {logits.shape}")
    predicted = (torch.sigmoid(logits[0, 1]) >= 0.5).numpy()
    mask = output / f"{case['id']}.png"
    Image.fromarray(predicted.astype(np.uint8) * 255).save(mask)
    return {
        "id": case["id"], "t1_sha256": case["sha256"]["t1"],
        "t2_sha256": case["sha256"]["t2"], "gt_sha256": case["sha256"]["gt"],
        "tp": int((predicted & truth & valid).sum()), "fp": int((predicted & ~truth & valid).sum()),
        "fn": int((~predicted & truth & valid).sum()), "tn": int((~predicted & ~truth & valid).sum()),
        "valid_pixels": int(valid.sum()), "target_positive_pixels": int((truth & valid).sum()),
        "model_seconds": seconds, "mask": mask.name, "sha256": sha256_file(mask),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=PRESETS)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--extension-sha", help="SHA-256 of the frozen 24-case official test extension")
    args = parser.parse_args()
    sys.path.insert(0, str(ASSETS / "deps"))
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    manifest_sha = args.extension_sha or MANIFEST_SHA
    manifest = json.loads(verified_bytes(args.manifest, manifest_sha))
    cases = manifest["cases"][:1] if args.smoke else manifest["cases"]
    expected_count, original_split = (24, "test") if args.extension_sha else (28, "val")
    if manifest["dataset"] != "BANDON" or len(manifest["cases"]) != expected_count or any(
        case["original_split"] != original_split or case["fair_split"] != "test" for case in cases
    ):
        raise ValueError(f"The frozen {expected_count}-case BANDON {original_split} manifest is required")
    args.output.mkdir(parents=True, exist_ok=False)
    model, weight_sha, model_sha, regime, epoch = construct_model(args.model)
    image_transform, target_transform = transforms()
    rows = []
    with torch.inference_mode():
        for case in cases:
            row = score_case(case, args.manifest.parent, args.output, model, image_transform, target_transform)
            rows.append(row)
            print(json.dumps(row), flush=True)
    totals = {key: sum(row[key] for row in rows) for key in (
        "tp", "fp", "fn", "tn", "valid_pixels", "target_positive_pixels", "model_seconds"
    )}
    if totals["tp"] + totals["fn"] != totals["target_positive_pixels"] or sum(
        totals[key] for key in ("tp", "fp", "fn", "tn")
    ) != totals["valid_pixels"]:
        raise ValueError("Inconsistent score denominators")
    tp, fp, fn = (totals[key] for key in ("tp", "fp", "fn"))
    totals["f1"] = 2 * tp / (2 * tp + fp + fn) if tp or fp or fn else None
    totals["iou"] = tp / (tp + fp + fn) if tp or fp or fn else None
    scores = {
        "model": args.model, "checkpoint_regime": regime, "checkpoint_epoch": epoch,
        "weight_sha256": weight_sha, "model_source_sha256": model_sha,
        "transform_source_sha256": TRANSFORM_SHA, "benchmark_config_commit": CONFIG_COMMIT,
        "manifest_sha256": manifest_sha, "device": "cpu", "torch": torch.__version__,
        "torchvision": torchvision.__version__, "torch_threads": torch.get_num_threads(),
        "decision_threshold": 0.5, "prediction_policy": "sigmoid(change logit) >= 0.5",
        "smoke": args.smoke, "total": totals, "cases": rows,
    }
    (args.output / "scores.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
