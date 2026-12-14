"""Score the native MATLAB IRG-McS core on the Italy or California reference pair."""
import argparse
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
from scipy.io import loadmat

from algorithms.irg_mcs.inference import COMMIT, execute_matlab, sha256
from evaluation.core import aggregate, counts, metrics, write_json


def evaluate_california(path):
    fields = loadmat(path, variable_names=("t1_L8_clipped", "logt2_clipped", "ROI"))
    first, second, labels = (fields[key][::4, ::4] for key in ("t1_L8_clipped", "logt2_clipped", "ROI"))
    if (first.shape != (875, 500, 11) or second.shape != (875, 500, 3) or labels.shape != (875, 500)
            or not np.isin(labels, (0, 1)).all() or not np.isfinite(first).all() or not np.isfinite(second).all()):
        raise ValueError("Unexpected California reference array")
    out = ROOT / "reports" / "labelled-task-coverage" / f"california-irg-mcs-{uuid4().hex[:8]}"
    out.mkdir(parents=True)
    policy = {"superpixels": 2000, "iterations": 6, "lambda": 0.05, "rng_seed": 42}
    runtime, rows = None, []
    for top, bottom in ((0, 438), (438, 875)):
        tile = out / f"rows-{top}-{bottom}"
        tile.mkdir()
        # The publisher already log-transformed SAR and normalized its
        # channels. IRG-McS's California demo skips an additional SAR log.
        native, runtime, log = execute_matlab(
            {"before": first[top:bottom], "after": second[top:bottom], "types": ["optical", "optical"],
             "policy": policy}, tile)
        mask = np.asarray(native["mask"])
        truth = labels[top:bottom] == 1
        if mask.shape != truth.shape or not np.isin(mask, (0, 1)).all():
            raise ValueError("Unexpected California IRG-McS mask")
        output = tile / "mask_label.png"
        Image.fromarray(mask.astype(np.uint8)).save(output)
        rows.append({"rows": [top, bottom], **counts(mask == 1, truth), "native_metadata": native["native_metadata"],
                     "log": str(log), "prediction_sha256": sha256(output)})
    write_json(out / "per_sample.json", rows)
    write_json(out / "summary.json", {"dataset": "UiT California 2017", "source": "https://sites.google.com/view/luppino/data",
               "source_sha256": sha256(path), "scores": aggregate(rows), "policy": policy, "runtime": runtime,
               "scope": "Landsat 8 and log-transformed Sentinel-1A. Whole 875x500 stride-four grid, two nonoverlapping graph runs.",
               "limit": "Publisher reference thresholds another SAR image pair by hand. One flood, prepared array offline scoring; graph split differs from the paper's original protocol."})
    print(out / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "RS-Dataset" / "IRG-Italy")
    parser.add_argument("--california", type=Path)
    args = parser.parse_args()
    if args.california:
        evaluate_california(args.california)
        return
    data, hashes = {}, {}
    for role, filename in (("before", "Italy_1.bmp"), ("after", "Italy_2.bmp"), ("label", "Italy_gt.bmp")):
        path = args.dataset / filename
        with Image.open(path) as source:
            if source.format != "BMP" or source.mode != "RGB":
                raise ValueError(f"Unexpected Italy raster encoding: {filename}")
            data[role] = np.array(source)
        hashes[filename] = sha256(path)
    label = data["label"][:, :, 0]
    if data["before"].shape != data["after"].shape or data["before"].shape[:2] != label.shape:
        raise ValueError("Italy grids must have identical pixel dimensions")
    if not np.isin(label, (0, 255)).all():
        raise ValueError("Expected author Italy binary BMP label")
    out = ROOT / "reports" / "labelled-task-coverage" / f"italy-irg-mcs-{uuid4().hex[:8]}"
    out.mkdir(parents=True)
    policy = {"superpixels": 2000, "iterations": 6, "lambda": 0.05, "rng_seed": 42}
    native, runtime, log = execute_matlab({**data, "types": ["optical", "optical"], "policy": policy}, out)
    mask = np.asarray(native["mask"])
    if mask.shape != label.shape or not np.isin(mask, (0, 1)).all():
        raise ValueError("Unexpected native IRG-McS mask")
    path = out / "mask_label.png"
    Image.fromarray(mask.astype(np.uint8)).save(path)
    write_json(out / "summary.json", {"dataset": "IRG-McS Italy", "scope": "single optical-optical author pair, native BMP grid",
               "source": f"https://github.com/yulisun/IRG-McS/tree/{COMMIT}/datasets", "input_sha256": hashes,
               "scores": metrics(counts(mask == 1, label == 255)), "policy": policy,
               "native_metadata": native["native_metadata"], "runtime": runtime, "log": str(log),
               "prediction_sha256": sha256(path), "prediction": str(path),
               "limit": "Native algorithm benchmark without geospatial metadata; 2000 superpixels use the project's maximum, not the author's 5000 demo setting or a multi-scene optical-SAR comparison"})
    print(out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
