"""Append the original MCI deployment without changing five-model evidence."""
from pathlib import Path
import shutil

from .core import ROOT, digest_json, read_json, sha256_file, write_json
from .extend_snunet import FROZEN_PROTOCOL_SHA

BASE = ROOT / "work/mci-unified-eval-20261123"
OLD = ROOT / "work/model-suitability-eval-20261122"
SNUNET_BASE = ROOT / "work/snunet-unified-eval-20261123"
PROFILE = "mci_original_full_resident"
EXPECTED_WEIGHT_SHA = "34c6926342c40fdd6d50b43d50257cb46cb6b61763448de9ee551828a64b3eb9"


def immutable_json(path, value):
    if path.exists():
        if digest_json(read_json(path)) != digest_json(value):
            raise ValueError("Refusing to change existing deployment/provenance: " + str(path))
    else:
        write_json(path, value)


def main():
    if digest_json(read_json(OLD / "prepared/protocol.json")) != FROZEN_PROTOCOL_SHA:
        raise ValueError("Frozen protocol changed")
    checkpoint = ROOT / "Multi_change/models_ckpt/MCI_model.pth"
    if sha256_file(checkpoint) != EXPECTED_WEIGHT_SHA:
        raise ValueError("Selected original MCI checkpoint changed")
    sources = [(OLD / "prepared" / name, Path("prepared") / name) for name in
               ("protocol.json", "manifest.json", "stress_manifest.json")]
    for model in ("ddpm_cd", "changeformer", "bit", "tinycd", "snunet"):
        source_base = SNUNET_BASE if model == "snunet" else OLD
        sources.extend((source_base / "clean" / model / name, Path("clean") / model / name) for name in
                       ("metrics.json", "identity.json", "protocol.json", "per_image.csv", "predictions.npz", "sessions.json"))
    sources.append((SNUNET_BASE / "snunet_deployment.json", Path("snunet_deployment.json")))
    records = []
    for source, rel in sources:
        target = BASE / rel
        digest = sha256_file(source)
        if target.exists():
            if sha256_file(target) != digest:
                raise ValueError("Imported evidence differs: " + str(target))
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        records.append(dict(source=str(source), copy=str(target), sha256=digest))
    immutable_json(BASE / "imported_accuracy_provenance.json", dict(
        protocol_sha256=FROZEN_PROTOCOL_SHA, files=records,
        note="Old five clean accuracy results are byte-identical imports for a fresh common six-model cost audit. All previous stress/full-pass evidence remains at its original location; no old costs are relabelled."))
    immutable_json(BASE / "mci_deployment.json", dict(
        profile=PROFILE, protocol_sha256=FROZEN_PROTOCOL_SHA,
        note="Append-only MCI supplement; generic data/scoring/stress/runtime settings remain frozen.",
        input="RGB native256x256, batch1 FP32, no resizing or TTA",
        normalization=dict(range_before=[0, 255], mean=[0.39073*255, 0.38623*255, 0.32989*255],
                           std=[0.15329*255, 0.14628*255, 0.13648*255],
                           arithmetic="Original float32 CHW arrays, sequential per-channel subtract/divide using Python scalar mean/std"),
        classes={"0":"background", "1":"road_change", "2":"building_change"},
        output="Original three-class logits -> NumPy argmax(axis=1) -> class2 equals building1; classes0/1 equal binary0; no threshold or postprocessing",
        checkpoint_sha256=EXPECTED_WEIGHT_SHA, checkpoint_path=str(checkpoint),
        checkpoint_bytes=checkpoint.stat().st_size,
        source=dict(repository="https://github.com/Chen-Yang-Liu/Change-Agent", implementation="Multi_change/model",
                    checkpoint_origin="Existing local official MCI_model.pth used in reproduced demo; pinned by exact SHA256. Training source revision not established.",
                    deployment="Current repository architecture and weights actually used by original Change_Perception; qualified local imports; complete coverage of all current state tensors with shape checks. Checkpoint-only encoder_trans keys ignored by original strict=False are explicitly recorded and excluded, then remaining state loads strictly. Redundant backbone initialization bypassed before complete encoder weights load."),
        checkpoint_compatibility="CPU audit: encoder176 keys and decoder52 keys match strictly. Current encoder_trans uses966 keys, all present; checkpoint has1908 keys, leaving942 checkpoint-only keys ignored by original predict.py. Exact ignored names/count/elements and strict load reports are in adapter configuration and sessions. This is the current repository deployment, not proof of complete paper architecture reproduction.",
        residency="Original complete encoder + encoder_trans + caption decoder all resident in eval FP32 on GPU. Caption decoder is not sampled in the detection timing; its weights count in memory. Encoder_trans.forward includes original caption-neck operations without pruning.",
        inference="torch.inference_mode(); detection IO/validation/preprocessing/model forward/CPU argmax/binary extraction included; no caption generation, output PNG writes, logging, GT or metrics inside timer",
        comparison_scope="Building detection on current task, not full three-class MIoU, caption quality or original paper table reproduction."))
    print("PREPARED MCI extension " + str(BASE), flush=True)


if __name__ == "__main__":
    main()
