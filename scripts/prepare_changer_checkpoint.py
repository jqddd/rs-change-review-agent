"""Extract all tensors from one hash-pinned author checkpoint, never run its config."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA256 = "7bf62cda4bb3cd3292dc1329b07947dcad42cb3ca85b70f30818459fdba19815"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, default=ROOT / "RS-Weight/changer_s2looking/changer_r18_s2looking_state_dict.pt")
    args = p.parse_args()
    if hashlib.sha256(args.source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Not the exact verified public S2Looking author checkpoint")
    import torch
    # Legacy author file includes numpy optimizer scalars; only this pinned file
    # uses pickle loading. The service loads the resulting tensors weights_only.
    checkpoint = torch.load(args.source, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"]
    if len(state) != 173 or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("Unexpected task state_dict")
    if args.output.exists():
        existing = torch.load(args.output, map_location="cpu", weights_only=True)
        if set(existing) != set(state) or any(not torch.equal(existing[k], v) for k,v in state.items()):
            raise ValueError("Existing output differs; choose a fresh output file")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state), args.output)
    meta = checkpoint["meta"]
    info = {"source_sha256": SOURCE_SHA256, "source_file_bytes": args.source.stat().st_size,
        "tensor_count": len(state), "all_source_state_tensors_retained": True,
        "config_executed": False, "training_dataset": "S2Looking",
        "runtime_checkpoint": {"filename": args.output.name, "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(), "size_bytes": args.output.stat().st_size},
        "source_url": "https://drive.google.com/file/d/1yR-ORxgj7Hjm-J83Htv0rQiNc6w8x1Gs/view",
        "training_environment": meta.get("env_info"), "author_experiment": meta.get("exp_name"),
        "classes": list(meta.get("CLASSES", [])), "author_config_text": meta.get("config"),
        "warnings": ["Full source split uses test also as validation; do not treat author checkpoint selection as a new blind test.", "Code Apache2.0; task weights and S2Looking imagery permissions require separate review before redistribution."]}
    record = args.output.with_suffix(".json")
    record.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in info.items() if k not in {"author_config_text", "training_environment"}},ensure_ascii=False,indent=2))

if __name__ == "__main__":
    main()
