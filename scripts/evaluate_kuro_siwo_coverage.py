"""Score FloodViT and a fixed SAR backscatter-change baseline on Kuro Siwo GRD subsets."""
import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
import re
import sys
import tarfile
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
import torch

from algorithms.floodvit.inference import MEAN, STD, build_model
from algorithms.sar_change.inference import detect_changes, to_db
from evaluation.core import aggregate, counts, read_json, semantic_metrics, sha256_file, write_json

DATA = ROOT / "RS-Dataset" / "Kuro-Siwo"
VIEWS = ("flood", "sec1", "sec2")
BANDS = tuple(f"{phase}_{band}.npy" for phase in VIEWS for band in ("vv", "vh"))
FIELDS = {*BANDS, "info.json", "mask.npy", "valid_mask.npy"}


def prefix_examples(path):
    # The official archive is uncompressed. Only complete leading records are
    # usable in an HTTP prefix, even if later tar payload bytes are truncated.
    fields, current = {}, ""
    with tarfile.open(path, "r|") as source:
        try:
            for member in source:
                match = re.fullmatch(r"(\d{6})\.(.+)", member.name)
                if not match or not member.isfile() or member.size > 300_000:
                    raise ValueError(f"Unexpected Kuro Siwo archive member {member.name}")
                name, field = match.groups()
                if name != current:
                    fields, current = {}, name
                if field not in FIELDS:
                    continue
                data = source.extractfile(member).read()
                fields[field] = json.loads(data) if field == "info.json" else np.load(BytesIO(data), allow_pickle=False)
                if fields.keys() == FIELDS:
                    yield name, fields
        except tarfile.ReadError as exc:
            if str(exc) != "unexpected end of data":
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    weight = ROOT / "RS-Weight" / "floodvit" / "floodvit_state_dict.pt"
    checkpoint = read_json(ROOT / "algorithms" / "floodvit" / "checkpoint.json")
    if sha256_file(weight) != checkpoint["tensor_checkpoint_sha256"]:
        raise ValueError("FloodViT task checkpoint checksum mismatch")
    torch.set_num_threads(4)
    model = build_model()
    state = torch.load(weight, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(args.device).eval()
    policy = read_json(ROOT / "configs" / "policies" / "sar_change_research_v1.json")
    out = ROOT / "reports" / "labelled-task-coverage" / f"kuro-siwo-grd-{uuid4().hex[:8]}"
    out.mkdir(parents=True)
    rows, sources, events = [], {}, defaultdict(list)
    used = set()
    matrix = np.zeros((3, 3), dtype=np.int64)
    for source in sorted(DATA.glob("test-grd-shard*-prefix.tar")):
        sources[source.name] = {"bytes": source.stat().st_size, "sha256": sha256_file(source)}
        for name, row in prefix_examples(source):
            meta = row["info.json"]
            if meta["grid_id"] in used:
                raise ValueError("Repeated source grid ID")
            used.add(meta["grid_id"])
            labels, quality = (row[key] for key in ("mask.npy", "valid_mask.npy"))
            if any(row[key].shape != (1, 224, 224) for key in (*BANDS, "mask.npy", "valid_mask.npy")):
                raise ValueError("Expected six 224x224 SAR bands and matching masks")
            if not np.isin(quality, (0, 1)).all():
                raise ValueError("Unexpected validity encoding")
            data = np.concatenate([row[key] for key in BANDS])
            valid = (quality[0] == 1) & np.isfinite(data).all(axis=0) & (data >= 0).all(axis=0)
            if not valid.any():
                continue
            scaled = (np.clip(np.where(valid, data, 0), 0, .15) - np.tile(MEAN, (3, 1, 1))) / np.tile(STD, (3, 1, 1))
            with torch.inference_mode():
                logits = model(torch.from_numpy(scaled.astype(np.float32))[None].to(args.device))
            if logits.shape != (1, 3, 224, 224) or not torch.isfinite(logits).all():
                raise ValueError("Invalid FloodViT output")
            flood = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
            # The pair baseline uses the closer pre-event view, fixed before scoring.
            phase = max(("SL1", "SL2"), key=lambda key: meta["sources"][key]["source_date"])
            before, av = to_db(data[2 if phase == "SL1" else 4], valid, "linear_power")
            after, bv = to_db(data[0], valid, "linear_power")
            common = av & bv
            change = detect_changes(after - before, common, policy)["mask"]
            truth = labels[0]
            if not np.isin(truth[valid], (0, 1, 2, 3)).all():
                raise ValueError("Unexpected valid flood label")
            # The release contains code 3 outside the three documented classes.
            # Exclude it only from scoring, without changing the model input.
            score_valid = valid & (truth != 3)
            common &= score_valid
            matrix += np.bincount(3 * truth[score_valid].astype(np.int64) + flood[score_valid], minlength=9).reshape(3, 3)
            event = str(meta["actid"])
            info = {"name": f"{source.stem}-{name}", "event": event, "grid_id": meta["grid_id"],
                    "available_dates": {key: value["source_date"] for key, value in meta["sources"].items()},
                    "valid_pixels_floodvit": int(valid.sum()), "common_scored_pixels": int(common.sum()),
                    "undocumented_code_3_pixels": int((valid & (truth == 3)).sum()),
                    "floodvit": counts(flood[common] == 2, truth[common] == 2),
                    "sar_change": counts(change[common] == 1, truth[common] == 2)}
            for suffix, values in (("floodvit", np.where(valid, flood, 255)), ("sar_change", change)):
                path = out / f"{info['name']}-{suffix}.png"
                Image.fromarray(values.astype(np.uint8)).save(path)
                info[f"{suffix}_sha256"] = sha256_file(path)
            rows.append(info)
            events[event].append(info)
        print(source.name, len(rows), str(sorted(events)), flush=True)
    if not rows:
        raise ValueError("No complete valid Kuro Siwo test records in the local prefixes")
    write_json(out / "per_sample.json", rows)
    write_json(out / "summary.json", {"dataset": "Kuro Siwo BlackBench GRD", "sources": sources,
               "revision": "6c04bdb6cab5018638778963cbeff8e1a4de1963", "checkpoint": checkpoint,
               "dataset_source": "https://huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-Webdataset",
               "scope": "All complete source records in four fixed test-shard prefixes, not the full benchmark or a geographically representative sample.",
               "device": args.device, "sample_count": len(rows), "event_counts": {k: len(v) for k, v in events.items()},
               "floodvit_semantic": semantic_metrics(matrix, [0, 1, 2]), "sar_change_policy": policy,
               "floodvit_flood_scores": aggregate([row["floodvit"] for row in rows]),
               "sar_change_flood_scores": aggregate([row["sar_change"] for row in rows]),
               "limit": "Shared scores use the published flood class; generic SAR change has no reference for non-flood changes. Undocumented code 3 is excluded from scoring only. Offline array scoring, without adding CRS or acquisition metadata."})
    print(out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
