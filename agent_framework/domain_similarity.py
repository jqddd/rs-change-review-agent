"""Rank an RGB pair against the frozen local domain reference features."""

import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys


DOMAINS = {"levircd", "levirplus", "mci", "s2looking", "fotbcd", "bandon", "gz", "second"}
APPROVED_DOMAINS = DOMAINS | {"valaiscd"}
BASE_ROWS_SHA256 = "0229cef505d4b3d79125d70965e605a7ae6e888bb4d0d7b7fa5ab72962a28e39"
BASE_TEMPLATE = "d38e756e0edf1695d75b529913df097675e1eebf5f041a5747439cd46c3ae379"
FEATURE_SIZES = {"stats": {"color": 48, "texture": 28}, "dino": {"vector": 768}}


def row_digest(rows):
    return sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def library_domains(config):
    """Validate the approved ordered reference list before accepting any ranking."""
    version = config["format"]
    if type(version) is not int or version not in (1, 2):
        raise ValueError("unsupported domain feature library format")
    rows = config["references"]
    counts = {domain: 10 for domain in DOMAINS} if version == 1 else config["domain_counts"]
    if (not isinstance(rows, list) or not isinstance(counts, dict)
            or not DOMAINS <= counts.keys() <= APPROVED_DOMAINS
            or any(type(n) is not int or n <= 0 for n in counts.values())
            or Counter(row["domain"] for row in rows) != counts):
        raise ValueError("unexpected reference domains or counts")
    if version == 2:
        if (set(counts) != APPROVED_DOMAINS or config["parent_manifest_sha256"] != BASE_TEMPLATE
                or len(rows) <= 80 or row_digest(rows[:80]) != BASE_ROWS_SHA256
                or row_digest(rows[80:]) != config["increment_sha256"]):
            raise ValueError("ordered reference digest mismatch")
        ids, pixels = set(), set()
        for row in rows:
            pair = row["rgb_sha256"]
            if (set(row) != {"id", "domain", "rgb_sha256"} or not isinstance(row["id"], str)
                    or not re.fullmatch("[0-9a-f]{24}", row["id"]) or row["id"] in ids
                    or not isinstance(pair, list) or len(pair) != 2
                    or any(not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h) for h in pair)
                    or pair[0] == pair[1] or pixels.intersection(pair)):
                raise ValueError("invalid or duplicate reference identity")
            ids.add(row["id"])
            pixels.update(pair)
    return frozenset(counts)


def single_thread():
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def read_rgb(path):
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        if (image.format != "PNG" or image.get_format_mimetype() != "image/png"
                or image.mode != "RGB" or image.size != (256, 256)
                or getattr(image, "n_frames", 1) != 1 or "transparency" in image.info):
            raise ValueError("expected a single native 256x256 opaque RGB PNG with default orientation")
        image.load()
        if image.getexif().get(274, 1) != 1:
            raise ValueError("expected default PNG orientation")
        return np.array(image)


def load_encoder(config, family):
    source = config["sources"][family]
    source_path = Path(source["path"])
    source_bytes = source_path.read_bytes()
    if sha256(source_bytes).hexdigest() != source["sha256"]:
        raise ValueError(f"{family} feature source SHA-256 mismatch")
    name = f"_scene_c_{family}_features"
    spec = importlib.util.spec_from_file_location(name, source_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(source_bytes, str(source_path), "exec"), module.__dict__)
    if family == "stats":
        import cv2

        cv2.setNumThreads(1)
        return module, module.features

    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    encode = module.make_encoder(config["weights"], config["model_config"], verify_official=True)
    return module, lambda before, after: {"vector": encode(before, after)}


def rank_features(family, module, query, references, domains):
    grouped = {domain: [] for domain in dict.fromkeys(domains)}
    for index, domain in enumerate(domains):
        grouped[domain].append({key: matrix[index] for key, matrix in references.items()})

    if family == "stats":
        scales = module.fit(row for items in grouped.values() for row in items)
        distances = {
            domain: min(module.distances(query, ref, scales)["exp4"]["distance"] for ref in rows)
            for domain, rows in grouped.items()
        }
    else:
        by_domain = {domain: [row["vector"] for row in rows] for domain, rows in grouped.items()}
        scores = module.compute_distances(query["vector"], by_domain)
        distances = {domain: score["exp5"]["distance"] for domain, score in scores.items()}
    return [{"dataset": domain, "distance": distance}
            for domain, distance in sorted(distances.items(), key=lambda item: (item[1], item[0]))]


def read_matrices(root, config, family):
    import numpy as np

    library_domains(config)
    blob = (root / f"{family}.npz").read_bytes()
    if sha256(blob).hexdigest() != config["files"][f"{family}.npz"]:
        raise ValueError(f"{family} library SHA-256 mismatch")
    with np.load(BytesIO(blob), allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(FEATURE_SIZES[family]):
            raise ValueError("unexpected feature matrices")
        references = {key: archive[key] for key in FEATURE_SIZES[family]}
    for key, width in FEATURE_SIZES[family].items():
        matrix = references[key]
        if (matrix.dtype != np.float64 or matrix.shape != (len(config["references"]), width)
                or not np.isfinite(matrix).all()):
            raise ValueError(f"invalid {family} {key} reference matrix")
        if family == "stats":
            bins = (16, 16, 16) if key == "color" else (10, 18)
            parts = np.split(matrix, np.cumsum(bins)[:-1], axis=1)
            if (matrix < 0).any() or any(not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-10) for p in parts):
                raise ValueError("invalid histogram normalization")
        elif not np.allclose(np.linalg.norm(matrix.reshape(-1, 384), axis=1),
                             1 / np.sqrt(2), rtol=0, atol=1e-10):
            raise ValueError("invalid DINO pair normalization")
    return references


def query_family(root, config, family, before, after):
    references = read_matrices(root, config, family)
    domains = [row["domain"] for row in config["references"]]
    module, encode = load_encoder(config, family)
    return rank_features(family, module, encode(before, after), references, domains)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--stats-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    single_thread()
    raw = (args.root / "manifest.json").read_bytes()
    digest = sha256(raw).hexdigest()
    if args.manifest_sha256 is not None and args.manifest_sha256 != digest:
        parser.error("feature manifest changed")
    config = json.loads(raw)
    library_domains(config)
    if args.stats_only:
        images = read_rgb(args.before), read_rgb(args.after)
        print(json.dumps(query_family(args.root, config, "stats", *images), allow_nan=False))
        return

    output = {"stats": [], "dino": []}
    unavailable = {}
    try:
        result = subprocess.run(
            [config["stats_python"], "-B", "-X", "utf8", "-m", __spec__.name,
             "--root", str(args.root), "--manifest-sha256", digest,
             "--before", str(args.before), "--after", str(args.after), "--stats-only"],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, encoding="utf-8", timeout=60,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "worker failed")
        output["stats"] = json.loads(result.stdout)
    except Exception as exc:
        unavailable["stats"] = str(exc)
    try:
        output["dino"] = query_family(args.root, config, "dino", read_rgb(args.before), read_rgb(args.after))
    except Exception as exc:
        unavailable["dino"] = str(exc)
    if unavailable:
        output["unavailable"] = unavailable
    print(json.dumps(output, allow_nan=False))


if __name__ == "__main__":
    main()
