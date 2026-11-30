"""Verify a retained binary prediction across the real building review tool calls."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image


def audit(record_path, backend):
    record = json.loads(record_path.read_text(encoding="utf-8"))
    review = record["review"]
    calls = record["invocations"]
    detector = "detect_building_change" if backend == "tinycd" else f"{backend}_detect_building_change"
    if review["outcome"] != "delivered" or review["evidence"]["backend"] != backend:
        raise ValueError("Requested backend did not deliver")
    if [call["tool"] for call in calls[-3:]] != [detector, "review_candidates", "stats_report"]:
        raise ValueError("Unexpected detection/review/statistics sequence")
    detection, check, stats = calls[-3:]
    mask = Path(detection["result"]["mask_path"])
    source = stats["arguments"]["request"]["inputs"]["building"]
    row = json.loads(Path(stats["result"]["json"]).read_text(encoding="utf-8"))["building"]
    decision = row["review_decision"]
    if not all(Path(path) == mask for path in (check["arguments"]["mask"]["path"], source["mask"],
                                               row["mask"], decision["selected"]["path"])):
        raise ValueError("A module consumed a different mask")
    digest = hashlib.sha256(mask.read_bytes()).hexdigest()
    if decision["disposition"] != "retain" or decision["selected"]["sha256"] != digest:
        raise ValueError("Decision does not retain the inspected mask")
    with Image.open(mask) as image:
        counts = dict((value, count) for count, value in image.getcolors(256))
    if set(counts) - {0, 1} or (counts.get(1, 0), sum(counts.values())) != (row["pixels"]["changed"], row["pixels"]["valid"]):
        raise ValueError("Reported pixel statistics disagree with the selected binary mask")
    print(backend, digest, row["pixels"]["changed"], row["pixels"]["valid"], row["regions"]["count"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("backend", choices=("tinycd", "bit", "snunet"))
    args = parser.parse_args()
    audit(args.record, args.backend)
