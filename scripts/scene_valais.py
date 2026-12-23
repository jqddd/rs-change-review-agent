"""Audit EPFL ValaisCD validation triples and measure the deployed building detectors offline."""
import argparse
from collections import Counter
import csv
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image

from agent_framework.domain_registry import BUILDING, ROOT
from agent_framework.domain_similarity import BASE_TEMPLATE, read_rgb, row_digest
from agent_framework.scene_detector import _TOOLS
from agent_framework.scene_history import _EXTERNAL
from scripts.build_fingerprints import _COLUMNS
from scripts.prepare_valais_review import REVISION, RELEASE

BASE = ROOT / "examples/scene_c/references"
BASE_INVENTORY = "6e3c572a86a49bd81c8635c87c310f78fb434ec64587b411c718e336f0379d4f"
PREVIOUS = ROOT / "reports/cross-domain-review/90edec8187/source-pair-index-range.json"
PREVIOUS_SHA = "7abc069167f00f028b94dc7d0ba6df5906c4e1cdbce71ea9babe3d6135e48447"
SIZE, HASH, ROLE, TOWN = RELEASE["val"]
TRIPLES = {"val": 1715, "test": 3234}
FIELDS = {"2017": "before", "2023": "after", "labels": "label"}
LABELS = {"unchanged": 0, "change": 1, "ignore": 255}
LEDGER = f"EPFL-ValaisCD-{REVISION[:12]}-val-TIFF"
BACKENDS = ("tinycd", "tinycd_whu", "mci")


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")


def write_json(path, record):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def unpack(raw, label=False):
    with Image.open(BytesIO(raw)) as img:
        if (img.format != "TIFF" or img.mode != ("L" if label else "RGB")
                or img.size != (256, 256) or img.n_frames != 1 or img.getexif().get(274, 1) != 1):
            raise ValueError("unexpected TIFF layout")
        data = np.asarray(img)
    if data.dtype != np.uint8 or (label and not np.isin(data, list(LABELS.values())).all()):
        raise ValueError("unknown sample or label encoding")
    return data


def zip_groups(archive, split="val"):
    expected = TRIPLES[split]
    groups = {}
    for info in archive.infolist():
        match = re.fullmatch(rf"{split}/(2017|2023|labels)/(\d+)\.tif", info.filename)
        if not match:
            continue  # Never deserialize the release's optional pickle indexes.
        band, key = match.groups()
        group = groups.setdefault(key, {})
        if band in group or not 0 < info.file_size <= 2_000_000:
            raise ValueError("invalid or duplicate source member")
        group[band] = info
    if len(groups) != expected or any(set(group) != FIELDS.keys() for group in groups.values()):
        raise ValueError(f"incomplete {split} triples")
    return groups


def prior_records():
    check(PREVIOUS, PREVIOUS_SHA)
    index = json.loads(PREVIOUS.read_bytes())
    refs = {s["id"]: s["zip_crc32"] for s in index["samples"] if s["role"] == "reference"}
    if index["revision"] != REVISION or len(refs) != 24:
        raise ValueError("unexpected historical validation panel")
    return refs


def sample_order(tile):
    return sha256(("valaiscd-v2-val-" + tile).encode()).digest()


def prepare(archive_path, work):
    """The entire Sierre release stays on the reference side. Never consume a test ZIP."""
    if archive_path.stat().st_size != SIZE:
        raise ValueError("expected the complete validation release")
    check(archive_path, HASH)
    check(BASE / "manifest.template.json", BASE_TEMPLATE)
    check(BASE / "inventory.csv", BASE_INVENTORY)
    prior = prior_records()
    original = json.loads((BASE / "manifest.template.json").read_bytes())
    pixels = {h for row in original["references"] for h in row["rgb_sha256"]}
    with (BASE / "inventory.csv").open(encoding="utf-8-sig", newline="") as f:
        old = list(csv.DictReader(f))
    files = {(r[_COLUMNS[0]], r[_COLUMNS[1]]): r[_COLUMNS[2]] for r in old}
    epochs = {h for pair in files for h in pair}
    if len(old) != 393:
        raise ValueError("unexpected baseline inventory")
    work.mkdir(parents=True, exist_ok=False)
    patches = work / "patches"
    patches.mkdir()
    rows, excluded, conflicts, inventory = [], [], [], []
    with ZipFile(archive_path) as archive:
        groups = zip_groups(archive)
        # Ordering depends on source keys only, never on labels, predictions or scores.
        for tile in sorted(groups, key=sample_order):
            group = groups[tile]
            key = "val-" + tile
            if key in prior and {FIELDS[k]: f"{v.CRC:08x}" for k, v in group.items()} != prior[key]:
                raise ValueError("old and current source bytes disagree")
            raw = [archive.read(group[band]) for band in FIELDS]  # also verifies each CRC
            a, b, label = [unpack(buf, i == 2) for i, buf in enumerate(raw)]
            file_a, file_b, file_y = [sha256(buf).hexdigest() for buf in raw]
            pair = (file_a, file_b)
            rgb = [sha256(img.tobytes()).hexdigest() for img in (a, b)]
            valid = int((label != 255).sum())
            if pair in files and files[pair] != "ValaisCD":
                conflicts.append(dict(pair=pair, domains=[files[pair], "ValaisCD"]))
            reason = None
            if pair in files or pair[::-1] in files:
                reason = "file_pair_seen_or_reversed"
            elif epochs.intersection(pair):
                reason = "repeated_epoch_bytes"
            elif not valid:
                reason = "no_valid_labels"
            elif rgb[0] == rgb[1] or pixels.intersection(rgb):
                reason = "repeated_epoch_pixels"
            if reason:
                excluded.append(dict(key=key, reason=reason))
                continue
            files[pair] = "ValaisCD"
            epochs.update(pair)
            pixels.update(rgb)
            for role, img in zip(FIELDS.values(), (a, b, label), strict=True):
                path = patches / f"{key}-{role}.png"
                Image.fromarray(img).save(path)
                with Image.open(path) as decoded:
                    if not np.array_equal(np.asarray(decoded), img):
                        raise ValueError("PNG export changed the decoded samples")
            rows.append(dict(key=key, id=row_digest(pair)[:24], domain="valaiscd",
                             file_sha256=list(pair), rgb_sha256=rgb, label_sha256=file_y,
                             label_pixels_sha256=sha256(label.tobytes()).hexdigest(),
                             valid=valid, positives=int((label == 1).sum()),
                             role="prior" if key in prior else "measurement"))
            inventory.append([*pair, "ValaisCD", LEDGER, "是"])
    additions = [r for r in rows if r["role"] == "measurement"][:10]
    if len(additions) != 10 or set(prior) != {r["key"] for r in rows if r["role"] == "prior"}:
        raise ValueError("insufficient disjoint reference pairs")
    for row in additions:
        row["role"] = "feature"
    with (work / "inventory.delta.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(_COLUMNS)
        writer.writerows(sorted(inventory))
    write_json(work / "pairs.json", rows)
    summary = dict(source_sha256=HASH, revision=REVISION, split="val", group=TOWN,
                   epochs=[2017, 2023], labels=LABELS, triples=len(groups), verified=len(rows),
                   roles=dict(Counter(r["role"] for r in rows)), excluded=excluded, conflicts=conflicts,
                   valid_pixels=sum(r["valid"] for r in rows), positive_pixels=sum(r["positives"] for r in rows),
                   cohort_sha256=row_digest(rows), inventory_sha256=digest(work / "inventory.delta.csv"))
    write_json(work / "audit.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


def read_pairs(work):
    rows = json.loads((work / "pairs.json").read_bytes())
    audit = json.loads((work / "audit.json").read_bytes())
    if (audit["source_sha256"] != HASH or audit["cohort_sha256"] != row_digest(rows)
            or audit["revision"] != REVISION or audit["split"] != "val" or audit["group"] != TOWN
            or audit["verified"] != len(rows) or len(rows) + len(audit["excluded"]) != TRIPLES["val"]
            or audit["inventory_sha256"] != digest(work / "inventory.delta.csv")
            or any(not re.fullmatch(r"val-\d+", r["key"]) for r in rows)):
        raise ValueError("source audit mismatch")
    prior = set(prior_records())
    keys = [r["key"] for r in rows]
    if (not prior.issubset(keys) or keys != sorted(set(keys), key=lambda k: sample_order(k[4:]))
            or len(keys) <= len(prior) + 10):
        raise ValueError("validation group order or membership changed")
    selected = set([key for key in keys if key not in prior][:10])
    inventory = []
    for row in rows:
        key = row["key"]
        expected = "prior" if key in prior else "feature" if key in selected else "measurement"
        pair = row["file_sha256"]
        if (row["role"] != expected or row["domain"] != "valaiscd" or row["id"] != row_digest(pair)[:24]
                or len(pair) != 2 or any(not re.fullmatch("[0-9a-f]{64}", h) for h in pair)):
            raise ValueError("invalid validation role or identity")
        inventory.append([*pair, "ValaisCD", LEDGER, "是"])
    with (work / "inventory.delta.csv").open(encoding="utf-8-sig", newline="") as stream:
        if list(csv.reader(stream, strict=True)) != [list(_COLUMNS), *sorted(inventory)]:
            raise ValueError("unexpected inventory fields")
    return rows


def input_paths(work, row):
    patches = work.resolve() / "patches"
    paths = [patches / f'{row["key"]}-{phase}.png' for phase in ("before", "after")]
    if [sha256(read_rgb(path).tobytes()).hexdigest() for path in paths] != row["rgb_sha256"]:
        raise ValueError("sample pixel digest mismatch")
    return paths


def detector_spec(backend):
    if backend not in BACKENDS:
        raise ValueError("unsupported measurement backend")
    if backend == "mci":
        dataset, sha = _EXTERNAL[backend]
        return {"dataset": dataset, "sha256": sha}
    return BUILDING[_TOOLS[backend]]


def detector_for(backend, weight):
    if backend not in BACKENDS:
        raise ValueError("unsupported measurement backend")
    if backend == "mci":
        import torch
        from mcp_services.mci_road.backend import RoadDetector

        # Same network and building projection as the pinned R031 Scene C adapter.
        # RoadDetector.detect() alone would instead return the road class.
        model = RoadDetector(weight.resolve(), device="cpu")

        @torch.inference_mode()
        def building_mask(before, after):
            logits = model.predict_logits(before, after)
            if tuple(logits.shape) != (1, 3, 256, 256) or not bool(torch.isfinite(logits).all()):
                raise ValueError("invalid MCI logits")
            return (logits[0].argmax(0) == 2).to(torch.uint8).numpy()

        return building_mask
    if backend == "tinycd":
        from mcp_services.tinycd.server import backend_factory
    else:
        from mcp_services.tinycd_whu.server import backend_factory
    return backend_factory(weight.resolve(), "cpu").detect


def mask_counts(mask, label):
    if mask.shape != label.shape or not np.isin(mask, (0, 1)).all():
        raise ValueError("unexpected detector output")
    valid = label != LABELS["ignore"]
    counts = np.bincount(2 * label[valid] + mask[valid].astype(np.uint8), minlength=4)
    return dict(zip(("tn", "fp", "fn", "tp"), counts.tolist(), strict=True))


def measure(work, backend, weight):
    tool = _TOOLS[backend]
    spec = detector_spec(backend)
    check(weight, spec["sha256"])
    detect = detector_for(backend, weight)
    rows = [r for r in read_pairs(work) if r["role"] == "measurement"]
    results = []
    for row in rows:
        before, after = input_paths(work, row)
        with Image.open(work / "patches" / f'{row["key"]}-label.png') as image:
            label = np.asarray(image)
        if sha256(label.tobytes()).hexdigest() != row["label_pixels_sha256"]:
            raise ValueError("label digest mismatch")
        mask = detect(before, after)
        results.append(dict(id=row["id"], mask_sha256=sha256(mask.tobytes()).hexdigest(),
                            **mask_counts(mask, label)))
        if len(results) % 200 == 0:
            print(backend, len(results), "of", len(rows), flush=True)
    check(weight, spec["sha256"])
    counts = {k: sum(r[k] for r in results) for k in ("tp", "fp", "fn", "tn")}
    tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
    if sum(counts.values()) != sum(r["valid"] for r in rows) or tp + fn != sum(r["positives"] for r in rows):
        raise ValueError("measured support does not cover the frozen cohort")
    record = dict(evaluation_id=f"scene-c-v2-valaiscd-val-{backend}", tool=tool,
                  checkpoint_sha256=spec["sha256"], training_domain=spec["dataset"], domain="valaiscd",
                  task="building_change", subset_role="advisory_validation", split="val",
                  source_group=TOWN, source_sha256=HASH, cohort_sha256=row_digest(rows),
                  window=[0, 0, 256, 256], labels=LABELS, sample_count=len(rows),
                  valid_pixels=sum(counts.values()), **counts, change_f1=2 * tp / (2 * tp + fp + fn))
    write_json(work / f"{backend}.per_pair.json", results)
    write_json(work / f"{backend}.json", record)
    print(json.dumps(record))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    actions = p.add_subparsers(dest="action", required=True)
    actions.add_parser("prepare").add_argument("archive", type=Path)
    score = actions.add_parser("measure")
    score.add_argument("backend", choices=BACKENDS)
    score.add_argument("weight", type=Path)
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.archive, args.work)
    else:
        measure(args.work, args.backend, args.weight)


if __name__ == "__main__":
    main()
