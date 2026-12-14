"""Prepare an append-only SNUNet extension; never rewrite the four-model evidence."""
from pathlib import Path
import shutil

from .core import ROOT, digest_json, read_json, sha256_file, write_json

FROZEN_PROTOCOL_SHA = "daf1b124777a53c577f79d8c64466784d8782ca808a5600957d2326abd6f179f"
BASE = ROOT / "work/snunet-unified-eval-20261123"
OLD = ROOT / "work/model-suitability-eval-20261122"


def main():
    protocol = read_json(OLD / "prepared/protocol.json")
    if digest_json(protocol) != FROZEN_PROTOCOL_SHA:
        raise ValueError("Frozen four-model protocol changed")
    records = []
    relative = [Path("prepared") / name for name in ("protocol.json", "manifest.json", "stress_manifest.json")]
    for model in ("ddpm_cd", "changeformer", "bit", "tinycd"):
        relative.extend(Path("clean") / model / name for name in
                        ("metrics.json", "identity.json", "protocol.json", "per_image.csv", "predictions.npz", "sessions.json"))
    for rel in relative:
        source, target = OLD / rel, BASE / rel
        digest = sha256_file(source)
        if target.exists():
            if sha256_file(target) != digest:
                raise ValueError(f"Existing imported evidence differs: {target}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        records.append({"source": str(source), "copy": str(target), "sha256": digest})
    write_json(BASE / "imported_accuracy_provenance.json", {
        "note": "Byte-identical imports of old four-model clean accuracy for a fresh common cost audit. Old stress results remain in original base. No old timings are relabelled as new measurements.",
        "protocol_sha256": FROZEN_PROTOCOL_SHA, "files": records})
    write_json(BASE / "snunet_deployment.json", {
        "profile": "levir_c16", "protocol_sha256": FROZEN_PROTOCOL_SHA,
        "note": "Append-only deployment supplement to the frozen protocol, whose normalization table originally covered four models. All generic input, scoring, stress, timing and runtime settings are unchanged.",
        "input": "RGB 256x256, native resolution, no resizing, batch1 FP32",
        "normalization": {"range_before": [0, 255], "mean": [123.675, 116.28, 103.53], "std": [58.395, 57.12, 57.375]},
        "output": "argmax over two logits; class1=building change; no postprocessing",
        "converted_weight_sha256": "314d74b0b16261e6d0917b995673de660c7b13e02e475aeec019dca9e98ef671",
        "source": read_json(ROOT / "algorithms/snunet/opencd_source.json")})
    print(f"PREPARED append-only extension: {BASE}", flush=True)


if __name__ == "__main__":
    main()
