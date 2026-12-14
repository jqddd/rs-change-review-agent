"""Measure a raw-sample CVA baseline on the MathWorks/CiTIUS Bay Area example."""
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
from scipy.io import loadmat

from algorithms.hyperspectral_cva.inference import otsu_threshold
from evaluation.core import counts, metrics, sha256_file, write_json


def main():
    data = ROOT / "RS-Dataset" / "Hyperspectral" / "bayArea_dataset.mat"
    fields = loadmat(data, variable_names=["T1", "T2", "groundTruth"])
    before, after, truth = (fields[key] for key in ("T1", "T2", "groundTruth"))
    if before.shape != (600, 500, 224) or after.shape != before.shape or truth.shape != before.shape[:2]:
        raise ValueError("Unexpected Bay Area source dimensions")
    if not np.isin(truth, (0, 1, 2)).all():
        raise ValueError("Unexpected Bay Area label values")
    start = perf_counter()
    # The published example archive does not provide the operational tool's
    # reflectance scale, bad-band table or GeoTIFF geotransform.
    magnitude = np.zeros(truth.shape, dtype=np.float64)
    for band in range(before.shape[2]):
        change = after[..., band].astype(np.float64) - before[..., band]
        magnitude += np.square(change)
    magnitude = np.sqrt(magnitude)
    threshold = otsu_threshold(magnitude, bins=256)
    if threshold is None:
        raise ValueError("No Otsu split for the released scene")
    mask = magnitude > threshold
    elapsed = perf_counter() - start
    out = ROOT / "reports" / "labelled-task-coverage" / f"bayarea-cva-{uuid4().hex[:8]}"
    out.mkdir(parents=True)
    prediction = out / "mask_label.png"
    Image.fromarray(mask.astype(np.uint8)).save(prediction)
    write_json(out / "summary.json", {"dataset": "Bay Area AVIRIS 2013/2015",
               "source_example": "https://www.mathworks.com/help/images/change-detection-in-hyperspectral-images.html",
               "source_archive": "https://ssd.mathworks.com/supportfiles/image/data/bayArea_dataset.zip",
               "data_sha256": sha256_file(data), "prediction_sha256": sha256_file(prediction),
               "protocol": "Native whole pixel grid. Euclidean difference on raw sample units across all 224 bands. One 256-bin Otsu threshold, no tuning.",
               "ground_truth_rule": "Use the MathWorks example convention groundTruth > 0 for this archive only.",
               "label_counts": {str(k): int((truth == k).sum()) for k in (0, 1, 2)},
               "predicted_positives_by_reference_code": {str(k): int((mask & (truth == k)).sum()) for k in (0, 1, 2)},
               "threshold_raw_sample_units": threshold, "scores": metrics(counts(mask, truth > 0)),
               "seconds": elapsed, "limit": "CVA core diagnostic. The example archive does not certify per-date physical reflectance, wavelength/FWHM or geometric metadata for T15 MCP."})
    print(out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
