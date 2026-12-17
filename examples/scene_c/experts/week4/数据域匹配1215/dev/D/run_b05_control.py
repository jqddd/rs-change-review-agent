"""Run the pinned FAIR-EO BANDON weight on one authorized native-grid control."""

import argparse
import ast
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import runpy
from time import perf_counter


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PREFLIGHT_SHA = "2894087b42db8892bc2be6fce80927c4c72e28380d542e1ea7a0f456a98a98db"
TRANSFORM_HELPER = ROOT / "week3/BANDON-M5对比/扩展模型/run_bandon.py"


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def checked_path(pointer):
    path = (ROOT / pointer["path"]).resolve(strict=True)
    if not path.is_relative_to(ROOT) or sha256(path) != pointer["sha256"]:
        raise ValueError(f"Input or asset SHA-256 mismatch: {path.name}")
    return path


def load_config(case_id):
    preflight = HERE / "controls-preflight.json"
    if sha256(preflight) != PREFLIGHT_SHA:
        raise ValueError("Unexpected preflight SHA-256")
    config = json.loads(preflight.read_bytes())
    checked_path(config["manifest"])
    cases = [case for case in config["cases"] if case["id"] == case_id and case["backend"] == "B05"]
    if len(cases) != 1 or cases[0]["target_xywh"] != [0, 0, 256, 256]:
        raise ValueError("Expected one authorized B05 native-grid control")
    return cases[0], config["assets"]["B05"]


def native_model(model_path, weight_path, torch):
    tree = ast.parse(model_path.read_bytes(), filename=str(model_path))
    # Drop the training wrapper and its base; all the network layers and forward pass are upstream.
    tree.body = [node for node in tree.body
                 if not (isinstance(node, ast.ImportFrom) and node.module == "base.change_detection")
                 and not (isinstance(node, ast.ClassDef) and node.name == "TinyCD")]
    namespace = {"__name__": "fair_eo_tinycd"}
    exec(compile(tree, str(model_path), "exec"), namespace)
    model = namespace["TinyCDModel"](in_channels=3, num_classes=2, bkbn_name="efficientnet_b4",
                                     output_layer_bkbn="3", pretrained=False, freeze_backbone=False)
    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval()


def run(case_id):
    case, assets = load_config(case_id)
    inputs = {key: checked_path(pointer) for key, pointer in case["validated_inputs"].items()}
    paths = {key: checked_path(pointer) for key, pointer in assets.items()}
    if sha256(TRANSFORM_HELPER) != "0e17a5222a624adcb78944fb48df800eb713f6df8f09e303104c93ec509289b3":
        raise ValueError("Unexpected transform helper SHA-256")
    work = HERE / f"run-B05-{case_id}"
    work.mkdir()
    from PIL import Image
    import numpy as np
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    started = datetime.now(timezone.utc).isoformat()
    start = perf_counter()
    transform, _ = runpy.run_path(str(TRANSFORM_HELPER))["transforms"]()
    model = native_model(paths["upstream_model"], paths["weights"], torch)
    frames = []
    for name in ("before", "after"):
        with Image.open(inputs[name]) as image:
            if image.mode != "RGB" or image.size != (256, 256):
                raise ValueError("Expected a native 256×256 RGB input")
            frames.append(transform(np.asarray(image))[None])
    with torch.inference_mode():
        logits = model(*frames)
        if tuple(logits.shape) != (1, 2, 256, 256) or not bool(torch.isfinite(logits).all()):
            raise ValueError("Unexpected shape or non-finite BANDON logits")
        prediction = (torch.sigmoid(logits[0, 1]) >= 0.5).numpy().astype(np.uint8)

    with (work / "raw.png").open("xb") as stream:
        Image.fromarray(prediction * 255).save(stream, format="PNG")
    with (work / "mask.png").open("xb") as stream:
        Image.fromarray(prediction).save(stream, format="PNG")
    for pointer in (*case["validated_inputs"].values(), *assets.values()):
        checked_path(pointer)
    receipt = {
        "case_id": case_id, "backend": "B05", "input": case, "assets": assets,
        "raw_encoding": {"0": "unchanged", "255": "predicted_building_change"},
        "mask_encoding": {"0": "unchanged", "1": "predicted_building_change"},
        "support_is_separate": True,
        "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": perf_counter() - start, "predicted_changed_pixels": int(prediction.sum()),
        "raw_sha256": sha256(work / "raw.png"), "mask_sha256": sha256(work / "mask.png"),
    }
    with (work / "receipt.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(work.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_id")
    run(parser.parse_args().case_id)
