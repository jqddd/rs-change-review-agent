"""Extend both legacy feature matrices without raw v1 images and deploy a pinned local copy."""
import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from agent_framework.domain_similarity import (library_domains, load_encoder, read_matrices,
                                               read_rgb, row_digest, single_thread)
from agent_framework.scene_detector import _TOOLS
from agent_framework.scene_history import measurement_reference
from examples.scene_c.references.dino_features import DINO_CONFIG_SHA256, DINO_WEIGHT_SHA256
from scripts.build_domain_features import SOURCES
from scripts.build_fingerprints import update_database
from scripts.scene_valais import (BACKENDS, BASE, BASE_INVENTORY, BASE_TEMPLATE, check, detector_spec,
                                  digest, input_paths, read_pairs, write_json)


@contextmanager
def staged_directory(destination):
    """Publish only complete releases. Never overwrite a deployed or versioned directory."""
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch) / "stage"
        stage.mkdir()
        yield stage
        stage.rename(destination)


def sources():
    result = {}
    for family, (name, checksum) in SOURCES.items():
        path = BASE / name
        check(path, checksum)
        result[family] = {"path": str(path), "sha256": checksum}
    return result


def weights(model):
    checkpoint = model.resolve() / "model.safetensors"
    config = model.resolve() / "config.json"
    check(checkpoint, DINO_WEIGHT_SHA256)
    check(config, DINO_CONFIG_SHA256)
    return {"weights": str(checkpoint), "model_config": str(config)}


def extend_manifest(parent, additions):
    legacy = [{k: r[k] for k in ("id", "domain", "rgb_sha256")} for r in parent["references"]]
    extra = [{k: r[k] for k in ("id", "domain", "rgb_sha256")} for r in additions]
    rows = legacy + extra
    manifest = dict(format=2, parent_manifest_sha256=BASE_TEMPLATE, increment_sha256=row_digest(extra),
                    domain_counts=dict(sorted(Counter(r["domain"] for r in rows).items())),
                    sources={key: {"path": "../" + name, "sha256": pin}
                             for key, (name, pin) in SOURCES.items()}, references=rows)
    library_domains(manifest)
    return manifest


def write_family(work, family, model):
    """Run once per family in its own trusted interpreter."""
    single_thread()
    check(BASE / "manifest.template.json", BASE_TEMPLATE)
    parent = json.loads((BASE / "manifest.template.json").read_bytes())
    base = read_matrices(BASE, parent, family)
    additions = [r for r in read_pairs(work) if r["role"] == "feature"]
    config = extend_manifest(parent, additions)
    live = {"sources": sources()}
    if family == "dino":
        if model is None:
            raise ValueError("DINO requires the pinned local model folder")
        live.update(weights(model))
    module, encode = load_encoder(live, family)
    extra = [encode(*(read_rgb(path) for path in input_paths(work, row))) for row in additions]
    matrices = {key: np.vstack([matrix, *[row[key] for row in extra]]) for key, matrix in base.items()}
    target = work / (family + ".npz")
    with target.open("xb") as f:
        np.savez_compressed(f, **matrices)
    config["files"] = {target.name: digest(target)}
    loaded = read_matrices(work, config, family)
    for key in base:
        if not np.array_equal(loaded[key][:len(base[key])], base[key]):
            raise ValueError("old feature matrix changed")
    receipt = dict(sha256=digest(target), increment_sha256=config["increment_sha256"])
    if family == "stats":
        for name, arrays in (("parent_scales", base), ("expanded_scales", matrices)):
            receipt[name] = module.fit(dict(zip(arrays, row)) for row in zip(*arrays.values()))
    write_json(work / f"{family}.json", receipt)
    print(json.dumps(receipt))


def checked_measurement(work, backend, rows):
    record = json.loads((work / (backend + ".json")).read_bytes())
    results = json.loads((work / (backend + ".per_pair.json")).read_bytes())
    tool = _TOOLS[backend]
    spec = detector_spec(backend)
    projected = measurement_reference(record, tool, (spec["dataset"], spec["sha256"]), {"valaiscd"})
    if (not projected or record["sample_count"] != len(rows) or record["cohort_sha256"] != row_digest(rows)
            or [r["id"] for r in results] != [r["id"] for r in rows]
            or any(sum(r[k] for r in results) != record[k] for k in ("tp", "fp", "fn", "tn"))):
        raise ValueError("unbound validation aggregate")
    for row, r in zip(rows, results, strict=True):
        if (any(type(r[k]) is not int or r[k] < 0 for k in ("tp", "fp", "fn", "tn"))
                or r["tp"] + r["fn"] != row["positives"]
                or r["tn"] + r["fp"] != row["valid"] - row["positives"]):
            raise ValueError("validation pixel counts mismatch")
    return record


def build(work, destination):
    check(BASE / "manifest.template.json", BASE_TEMPLATE)
    parent = json.loads((BASE / "manifest.template.json").read_bytes())
    rows = read_pairs(work)
    config = extend_manifest(parent, [r for r in rows if r["role"] == "feature"])
    measured = [r for r in rows if r["role"] == "measurement"]
    config["measurements"] = [checked_measurement(work, k, measured) for k in BACKENDS
                              if (work / f"{k}.json").is_file()]
    config["inventory"] = {"base_sha256": BASE_INVENTORY, "delta_sha256": digest(work / "inventory.delta.csv")}
    config["files"] = {}
    with staged_directory(destination) as stage:
        copyfile(work / "inventory.delta.csv", stage / "inventory.delta.csv")
        for family in SOURCES:
            receipt = json.loads((work / (family + ".json")).read_bytes())
            if receipt["increment_sha256"] != config["increment_sha256"]:
                raise ValueError("inconsistent increment order")
            name = family + ".npz"
            config["files"][name] = receipt["sha256"]
            copyfile(work / name, stage / name)
            matrices = read_matrices(stage, config, family)
            for key, base in read_matrices(BASE, parent, family).items():
                if not np.array_equal(matrices[key][:len(base)], base):
                    raise ValueError("legacy rows not preserved")
        write_json(stage / "manifest.template.json", config)
    print("template_sha256", digest(destination / "manifest.template.json"))


def deploy(template, expected, root, stats_python, model):
    """Only bind paths locally. The checked-in release stays portable."""
    check(template, expected)
    config = json.loads(template.read_bytes())
    library_domains(config)
    if not stats_python.is_file():
        raise FileNotFoundError(stats_python)
    # Keep the virtualenv path, not the interpreter symlink target.
    config.update(sources=sources(), stats_python=str(stats_python.absolute()), **weights(model))
    check(BASE / "inventory.csv", BASE_INVENTORY)
    with staged_directory(root) as stage:
        lib = stage / "features"
        lib.mkdir()
        for family in SOURCES:
            name = family + ".npz"
            copyfile(template.parent / name, lib / name)
            read_matrices(lib, config, family)
        db = stage / "fingerprints.sqlite"
        total = update_database(BASE / "inventory.csv", db)
        if config["format"] == 2:
            if (config["parent_manifest_sha256"] != BASE_TEMPLATE
                    or config["inventory"]["base_sha256"] != BASE_INVENTORY):
                raise ValueError("wrong parent release")
            increment = template.parent / "inventory.delta.csv"
            check(increment, config["inventory"]["delta_sha256"])
            total += update_database(increment, db)
        write_json(lib / "manifest.json", config)
    print(json.dumps({"feature_manifest_sha256": digest(root / "features/manifest.json"),
                      "imported_rows": total, "feature_pairs": len(config["references"])}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    features = commands.add_parser("encode")
    features.add_argument("family", choices=SOURCES)
    features.add_argument("--work", required=True, type=Path)
    features.add_argument("--model", type=Path)
    pack = commands.add_parser("build")
    pack.add_argument("--work", required=True, type=Path)
    pack.add_argument("--output", required=True, type=Path)
    bind = commands.add_parser("deploy")
    for key in ("template", "root", "stats-python", "model"):
        bind.add_argument("--" + key, type=Path, required=True)
    bind.add_argument("--template-sha256", required=True)
    args = p.parse_args()
    if args.action == "encode":
        write_family(args.work, args.family, args.model)
    elif args.action == "build":
        build(args.work, args.output)
    else:
        deploy(args.template, args.template_sha256, args.root, args.stats_python, args.model)


if __name__ == "__main__":
    main()
