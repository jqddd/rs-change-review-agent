"""Pinned Changer S2Looking task checkpoint; whole-image inference only."""
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def preprocess(path):
    from mcp_services.common import validate_image
    path = validate_image(str(path), "image", (1024, 1024))
    with Image.open(path) as image:
        pixels = np.asarray(image, dtype=np.float32).copy()
    # PIL is already RGB, equivalent to OpenCV BGR followed by to_rgb=True.
    pixels = (pixels - np.array([123.675, 116.28, 103.53], dtype=np.float32))
    pixels /= np.array([58.395, 57.12, 57.375], dtype=np.float32)
    return torch.from_numpy(pixels.transpose(2, 0, 1).copy()).unsqueeze(0)


def load_state(model, state):
    if not isinstance(state, dict) or not state or not all(isinstance(x, torch.Tensor) for x in state.values()):
        raise ValueError("Expected complete tensor-only Changer state_dict")
    current = model.state_dict()
    missing = sorted(set(current)-set(state))
    extra = sorted(set(state)-set(current))
    shapes = [k for k in current if k in state and current[k].shape != state[k].shape]
    if missing or extra or shapes:
        raise ValueError(f"Checkpoint mismatch: missing={missing}, unexpected={extra}, shapes={shapes}")
    model.load_state_dict(state, strict=True)
    return {"strict": True, "tensor_count": len(state), "missing": [], "unexpected": [], "shape_mismatches": []}


class BuildingDetector:
    def __init__(self, weight_path: Path, device="auto"):
        from algorithms.changer_s2looking.model import ChangerS2Looking
        import json
        torch.set_num_threads(int(os.environ.get("RS_NUM_THREADS", "4")))
        selected = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if selected not in {"cpu", "cuda", "cuda:0"}:
            raise ValueError("Unsupported device")
        if selected.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; set RS_DEVICE=cpu")
        self.device = torch.device("cuda:0" if selected == "cuda" else selected)
        manifest = json.loads((ROOT / "algorithms/changer_s2looking/checkpoint.json").read_text(encoding="utf-8"))
        expected = manifest["runtime_checkpoint"]["sha256"]
        actual = hashlib.sha256(Path(weight_path).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError("Expected pinned tensor-only S2Looking task weight; run scripts/prepare_changer_checkpoint.py on the official source file")
        state = torch.load(weight_path, map_location="cpu", weights_only=True)
        self.model = ChangerS2Looking()
        self.load_report = load_state(self.model, state)
        self.model.eval().to(self.device)

    def detect(self, before, after):
        with torch.inference_mode():
            logits = self.model(preprocess(before).to(self.device), preprocess(after).to(self.device))
            if tuple(logits.shape) != (1, 2, 1024, 1024) or not torch.isfinite(logits).all():
                raise RuntimeError("Expected finite (1,2,1024,1024) logits")
            mask = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        return mask

    def provenance(self):
        return {"training_dataset": "S2Looking", "checkpoint_id": "changer-r18-s2looking-official-20220726",
                "architecture": "ChangerEx, IA_ResNetV1c18, exchange stages 1/2/3, FDAF, MixFFN",
                "upstream_reference_commit": "6c1ee51605311338f860eec7bc8a06b9f4f39abb",
                "implementation": "algorithms/changer_s2looking/model.py; inference-only port, eval BN for SyncBN",
                "preprocessing": "PIL RGB; (uint8 - RGB mean) / std; native 1024; no image resize/TTA",
                "prediction": "whole-image; bilinear resize logits align_corners=False; two-class argmax",
                "load_report": self.load_report, "pretrained_downloads": False,
                "paper_metrics_reproduced": False, "torch": torch.__version__}
