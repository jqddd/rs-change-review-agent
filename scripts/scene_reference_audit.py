"""Read-only geographic holdout and legacy leave-one-out tests for a frozen Scene C library."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image

from agent_framework.domain_similarity import (load_encoder, rank_features, read_matrices,
                                               row_digest, single_thread)
from agent_framework.scene_detector import _TOOLS
from agent_framework.scene_history import measurement_reference
from scripts.scene_reference_release import sources, weights
from scripts.scene_valais import (BACKENDS, BASE, BASE_INVENTORY, BASE_TEMPLATE, FIELDS, PREVIOUS,
                                  PREVIOUS_SHA, RELEASE, check, detector_for, detector_spec,
                                  mask_counts, read_pairs, unpack, write_json, zip_groups)


PILOT_SIZE = 32  # Seen in the initial retrieval and web checks. Reserve before scoring detectors.


def overlap_guard(work):
    """Legacy file hashes cover all 393 pairs. Legacy decoded hashes cover the 80 vectors."""
    check(BASE / "inventory.csv", BASE_INVENTORY)
    check(BASE / "manifest.template.json", BASE_TEMPLATE)
    parent = json.loads((BASE / "manifest.template.json").read_bytes())
    with (BASE / "inventory.csv").open(encoding="utf-8-sig", newline="") as stream:
        inventory = list(csv.reader(stream))[1:]
    files = {h for row in inventory for h in row[:2]}
    pixels = {h for row in parent["references"] for h in row["rgb_sha256"]}
    for row in read_pairs(work):
        files.update(row["file_sha256"])
        pixels.update(row["rgb_sha256"])
    return files, pixels


def test_pairs(archive_path, work, audit):
    size, pin, role, town = RELEASE["test"]
    if archive_path.stat().st_size != size:
        raise ValueError("expected the full Martigny test archive")
    check(archive_path, pin)
    check(PREVIOUS, PREVIOUS_SHA)
    old = {s["id"]: s["zip_crc32"] for s in json.loads(PREVIOUS.read_bytes())["samples"]
           if s["role"] == role}
    if len(old) != 128:
        raise ValueError("unexpected historical holdout")
    files, pixels = overlap_guard(work)
    seen = set()
    audit.update(test_group=town, test_sha256=pin, excluded=Counter(), overlap_reference=0)
    with ZipFile(archive_path) as z:
        groups = zip_groups(z, "test")
        if not set(old).issubset({"test-" + k for k in groups}):
            raise ValueError("missing historical holdout")
        audit["triples"] = len(groups)
        # Reserve all historical epochs first, including pixels shared with a later ID.
        def order(key):
            return "test-" + key not in old, sha256(("valaiscd-v2-external-" + key).encode()).digest()

        for key in sorted(groups, key=order):
            group = groups[key]
            sample = "test-" + key
            if sample in old and {FIELDS[k]: f"{v.CRC:08x}" for k, v in group.items()} != old[sample]:
                raise ValueError("old and new test members disagree")
            raw = [z.read(group[b]) for b in FIELDS]
            before, after, labels = [unpack(buf, i == 2) for i, buf in enumerate(raw)]
            pair = [sha256(buf).hexdigest() for buf in raw[:2]]
            rgb = {sha256(arr.tobytes()).hexdigest() for arr in (before, after)}
            repeated = bool(rgb.intersection(seen))
            seen.update(rgb)
            if files.intersection(pair) or pixels.intersection(rgb):
                audit["overlap_reference"] += 1
                audit["excluded"]["reference_epoch"] += 1
            elif sample in old:
                audit["excluded"]["historical_test"] += 1
            elif repeated or len(rgb) != 2:
                audit["excluded"]["duplicate_epoch"] += 1
            elif not (labels != 255).any():
                audit["excluded"]["no_valid_label"] += 1
            else:
                yield row_digest(pair)[:24], before, after, labels


def ranks(family, module, query, matrices, rows, skip=None):
    names = [r["domain"] for i, r in enumerate(rows) if i != skip]
    if skip is not None:
        matrices = {k: np.delete(m, skip, axis=0) for k, m in matrices.items()}
    return rank_features(family, module, query, matrices, names)


def summary(values):
    return dict(n=len(values), top1=values.count(1), top2=sum(v <= 2 for v in values),
                median_rank=float(np.median(values)))


def legacy_check(family, module, baseline, updated):
    result = {}
    before, after = [], []
    for idx, row in enumerate(baseline[1]):
        query = {k: m[idx] for k, m in baseline[0].items()}
        for group, save in [(baseline, before), (updated, after)]:
            ranking = ranks(family, module, query, *group, skip=idx)
            save.append([r["dataset"] for r in ranking])
    for label, positions in (("v1", before), ("v2", after)):
        result[label] = summary([rank.index(row["domain"]) + 1
                                 for row, rank in zip(baseline[1], positions, strict=True)])
    result["changed_top1"] = sum(a[0] != b[0] for a, b in zip(before, after, strict=True))
    return result


def evaluate(family, work, archive_path, model, output, template_sha256):
    single_thread()
    releases = []
    for root, pin in [(BASE, BASE_TEMPLATE), (BASE / "v2", template_sha256)]:
        template = root / "manifest.template.json"
        check(template, pin)
        config = json.loads(template.read_bytes())
        releases.append((read_matrices(root, config, family), config["references"]))
    live = {"sources": sources()}
    if family == "dino":
        if model is None:
            raise ValueError("--model is required for DINO")
        live.update(weights(model))
    module, encode = load_encoder(live, family)
    results = dict(family=family, template_sha256=template_sha256,
                   legacy_leave_one_out=legacy_check(family, module, *releases))
    queries, positions = [], []
    for key, a, b, _ in test_pairs(archive_path, work, results):
        ranking = ranks(family, module, encode(a, b), *releases[1])
        positions.append([r["dataset"] for r in ranking].index("valaiscd") + 1)
        queries.append({"id": key, "ranking": ranking})
        if len(queries) % 200 == 0:
            print(family, len(queries), flush=True)
    results.update(geographic_holdout=summary(positions), after_pilot=summary(positions[PILOT_SIZE:]),
                   query_ids_sha256=row_digest([q["id"] for q in queries]))
    print(json.dumps(results))
    # Query-level receipts belong in the local audit directory, never the release.
    write_json(output, {**results, "queries": queries})


def evaluate_detector(backend, work, archive_path, checkpoint, output, template_sha256):
    """Score a frozen backend on untouched queries. This output is never a build input."""
    single_thread()
    template = BASE / "v2/manifest.template.json"
    check(template, template_sha256)
    spec = detector_spec(backend)
    check(checkpoint, spec["sha256"])
    tool = _TOOLS[backend]
    deployed = (spec["dataset"], spec["sha256"])
    panel = json.loads(template.read_bytes())["measurements"]
    if not any(measurement_reference(r, tool, deployed, {"valaiscd"}) for r in panel):
        raise ValueError("backend not in the frozen validation panel")
    detect = detector_for(backend, checkpoint)
    audit = dict(backend=backend, tool=tool, training_domain=spec["dataset"], checkpoint_sha256=spec["sha256"],
                 template_sha256=template_sha256, pilot_excluded=PILOT_SIZE, role="evaluation_only")
    queries = []
    with TemporaryDirectory(dir=output.parent) as tmp:
        before, after = (Path(tmp).resolve() / n for n in ("before.png", "after.png"))
        for i, (key, a, b, labels) in enumerate(test_pairs(archive_path, work, audit)):
            if i < PILOT_SIZE:
                continue
            Image.fromarray(a).save(before, compress_level=0)
            Image.fromarray(b).save(after, compress_level=0)
            counts = mask_counts(detect(before, after), labels)
            queries.append(dict(id=key, **counts))
            if len(queries) % 200 == 0:
                print(backend, len(queries), flush=True)
    check(checkpoint, spec["sha256"])
    totals = {k: sum(q[k] for q in queries) for k in ("tp", "fp", "fn", "tn")}
    denominator = 2 * totals["tp"] + totals["fp"] + totals["fn"]
    audit.update(n=len(queries), valid_pixels=sum(totals.values()), **totals,
                 change_f1=2 * totals["tp"] / denominator if denominator else None,
                 query_ids_sha256=row_digest([q["id"] for q in queries]))
    print(json.dumps(audit))
    write_json(output, {**audit, "queries": queries})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=("stats", "dino", *BACKENDS))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--model", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--template-sha256", required=True)
    args = p.parse_args()
    if args.output.exists() or args.work.resolve() in args.output.resolve().parents:
        p.error("use a fresh output outside the reference work directory")
    if args.family in BACKENDS:
        if args.checkpoint is None:
            p.error("--checkpoint is required for detector evaluation")
        evaluate_detector(args.family, args.work, args.test, args.checkpoint, args.output, args.template_sha256)
    else:
        evaluate(args.family, args.work, args.test, args.model, args.output, args.template_sha256)


if __name__ == "__main__":
    main()
