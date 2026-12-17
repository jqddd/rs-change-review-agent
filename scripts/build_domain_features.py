"""Build the local feature library from the 80 frozen v4 reference pairs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

from agent_framework.domain_similarity import DOMAINS, load_encoder, read_rgb, single_thread


PUBLIC_SHA = "4b1cdb489a47d6f8cc9397b7ad3e6bdaf35a804db9cf6c3a7788203512932bfe"
MAPPING_SHA = "02660cda31550d83ad2da966794a082b542c6e12a75add3fd0f4b0fbc28064fa"
SOURCES = {
    "stats": ("stat_features.py", "207f41421dde7e19e324592822c31d1adf0305d613fd86ffab017461c29f0ca0"),
    "dino": ("dino_features.py", "643a1bb062137b6c1ffb390c8ffdc28d8dd429007a6ea150bc6962580fa40751"),
}


def read_reference_rows(path, expected):
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != expected:
        raise ValueError(f"frozen manifest SHA-256 mismatch: {path}")
    rows = [json.loads(line) for line in blob.decode("utf-8-sig").splitlines() if line.strip()]
    return [row for row in rows if row["split"] == "reference"]


def references_from_manifest(public, mapping):
    refs = read_reference_rows(public, PUBLIC_SHA)
    identities = read_reference_rows(mapping, MAPPING_SHA)
    by_id = {row["id"]: row for row in identities}
    if len(refs) != 80 or len(by_id) != 80 or {row["id"] for row in refs} != set(by_id):
        raise ValueError("anonymous and mapped reference IDs differ")
    references = []
    for row in sorted(refs, key=lambda ref: ref["domain_code"]):
        identity = by_id[row["id"]]
        if row["domain_code"] != identity["domain_code"]:
            raise ValueError("anonymous reference domain code mismatch")
        references.append({
            "id": row["id"], "domain": identity["domain"], "rgb_sha256": identity["rgb_sha256"],
            "before": row["before"], "after": row["after"],
        })
    domains = [row["domain"] for row in references]
    if set(domains) != DOMAINS or any(domains.count(domain) != 10 for domain in DOMAINS):
        raise ValueError("expected 10 references in each of eight domains")
    return references


def build_family(root, config, family):
    import numpy as np

    _, encode = load_encoder(config, family)
    features = []
    for row in config["references"]:
        images = read_rgb(row["before"]), read_rgb(row["after"])
        if [sha256(image.tobytes()).hexdigest() for image in images] != row["rgb_sha256"]:
            raise ValueError(f"frozen reference RGB SHA-256 mismatch: {row['id']}")
        features.append(encode(*images))
    arrays = {name: np.stack([row[name] for row in features]) for name in features[0]}
    np.savez_compressed(root / f"{family}.npz", **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--public", type=Path)
    parser.add_argument("--mapping", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--stats-python", type=Path)
    parser.add_argument("--stats-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    single_thread()
    root = args.root.resolve()
    if args.stats_only:
        config = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        build_family(root, config, "stats")
        return
    if not all((args.public, args.mapping, args.source, args.stats_python)):
        parser.error("--public, --mapping, --source and --stats-python are required")
    if root.exists():
        parser.error("feature output root already exists")

    source = args.source.resolve()
    config = {
        "format": 1, "public_sha256": PUBLIC_SHA, "mapping_sha256": MAPPING_SHA,
        "references": references_from_manifest(args.public, args.mapping),
        "stats_python": str(args.stats_python.resolve(strict=True)),
        "sources": {family: {"path": str(source / name), "sha256": digest}
                    for family, (name, digest) in SOURCES.items()},
        "weights": str(source / "dinov2-small" / "model.safetensors"),
        "model_config": str(source / "dinov2-small" / "config.json"),
    }
    root.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".features-", dir=root.parent))
    try:
        manifest = stage / "manifest.json"
        manifest.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        subprocess.run(
            [config["stats_python"], "-B", "-X", "utf8", "-m", __spec__.name,
             "--root", str(stage), "--stats-only"],
            cwd=Path(__file__).resolve().parents[1], check=True,
        )
        build_family(stage, config, "dino")
        config["files"] = {name: sha256((stage / name).read_bytes()).hexdigest()
                           for name in ("stats.npz", "dino.npz")}
        manifest.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        stage.rename(root)
    finally:
        if stage.exists():
            for name in ("manifest.json", "stats.npz", "dino.npz"):
                (stage / name).unlink(missing_ok=True)
            stage.rmdir()


if __name__ == "__main__":
    main()
