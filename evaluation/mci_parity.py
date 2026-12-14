"""Compare the evaluation adapter with the unchanged original demo on real inputs."""
import importlib.util
import sys

import numpy as np
import torch

from .core import ROOT, read_json, sha256_file, write_json
from .worker import configure_torch, environment_record
from .mci_adapter import MCI, source_record_mci, preprocess_image


def main():
    torch = configure_torch()
    base = ROOT / "work/mci-unified-eval-20261123"
    protocol = read_json(base / "prepared/protocol.json")
    clean = read_json(base / "prepared/manifest.json")
    stress = read_json(base / "prepared/stress_manifest.json")
    selected = []
    for group in ("building_positive", "no_annotated_change", "road_only"):
        info = next(row for row in clean["images"] if row["group"] == group)
        selected.append((info["name"], str(__import__('pathlib').Path(clean["data_root"])/"test/A"/info["name"]),
                         str(__import__('pathlib').Path(clean["data_root"])/"test/B"/info["name"])))
    for transform in ("shift_4_4", "blur_1_5", "noise_10"):
        info = next(row for row in stress["images"] if row["transform"] == transform and row["group"] == "building_positive")
        selected.append((info["name"], info["paths"]["A"], info["paths"]["B"]))
    adapter = MCI(device="cuda")
    sys.path.insert(0, str(ROOT / "Multi_change"))
    spec = importlib.util.spec_from_file_location("mci_original_demo_reference", ROOT / "Multi_change/predict.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    saved_argv = sys.argv
    try:
        sys.argv = [str(ROOT / "Multi_change/predict.py")]
        original = module.Change_Perception()
    finally:
        sys.argv = saved_argv
    records = []
    for name, before, after in selected:
        original_a, original_b = original.preprocess(before, after)
        if not torch.equal(original_a, preprocess_image(before)) or not torch.equal(original_b, preprocess_image(after)):
            raise ValueError("Preprocessing differs on " + name)
        with torch.inference_mode():
            classes = original.change_detection(before, after, str(base / "parity_original_mask.png"))
            expected = (classes == 2).astype(np.uint8)
            actual = adapter.detect(before, after)
        difference = int(np.count_nonzero(expected != actual))
        if difference:
            raise ValueError(f"Original prediction differs on {name}: {difference} pixels")
        records.append(dict(name=name, before=before, after=after, before_sha256=sha256_file(before),
                            after_sha256=sha256_file(after), preprocessing_equal=True, building_masks_equal=True,
                            differing_pixels=difference, predicted_building_pixels=int(actual.sum())))
        print("ORIGINAL PARITY PASS " + name, flush=True)
    write_json(base / "original_parity_audit.json", dict(status="PASS", cases=records,
        environment=environment_record(torch), source_sha256=source_record_mci(), configuration=adapter.configuration,
        scope="Unchanged original Change_Perception.change_detection vs adapter; 3 clean groups plus 3 positive stress cases. Both run in inference_mode, same frozen FP32 runtime. No caption sample in either path."))


if __name__ == "__main__":
    main()
