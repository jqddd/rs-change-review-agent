"""Rank an RGB pair against the frozen local domain reference features."""

import argparse
from hashlib import sha256
import importlib.util
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys


DOMAINS = {"levircd", "levirplus", "mci", "s2looking", "fotbcd", "bandon", "gz", "second"}
FEATURE_SIZES = {"stats": {"color": 48, "texture": 28}, "dino": {"vector": 768}}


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


def query_family(root, config, family, before, after):
    import numpy as np

    domains = [row["domain"] for row in config["references"]]
    if set(domains) != DOMAINS or len(domains) != 80 or any(domains.count(domain) != 10 for domain in DOMAINS):
        raise ValueError("expected 10 references in each of eight domains")
    blob = (root / f"{family}.npz").read_bytes()
    if sha256(blob).hexdigest() != config["files"][f"{family}.npz"]:
        raise ValueError(f"{family} library SHA-256 mismatch")
    with np.load(BytesIO(blob), allow_pickle=False) as archive:
        references = {key: archive[key] for key in FEATURE_SIZES[family]}
    for key, width in FEATURE_SIZES[family].items():
        matrix = references[key]
        if (matrix.dtype != np.float64 or matrix.shape != (len(domains), width)
                or not np.isfinite(matrix).all()):
            raise ValueError(f"invalid {family} {key} reference matrix")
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
    if config["format"] != 1:
        parser.error("unsupported domain feature library format")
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
