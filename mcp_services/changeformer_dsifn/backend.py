"""Strict DSIFN task checkpoint on the unchanged upstream ChangeFormerV6 network."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "algorithms/changeformer"
UPSTREAM_COMMIT = "afd1b7ed640aa265a2c730de958416ae7356a2f9"
EXPECTED_WEIGHT_SHA256 = "df2bc1e3e48980c6d6f5dfd226eaea38a0a950f62f117b0a0f903f2c9b491330"


def validate_native_image(path: Path) -> Path:
    """Reject unsupported grids/channels instead of silently resizing the input."""
    path = Path(path).expanduser()
    if not path.is_absolute():
        raise ValueError("Image paths must be absolute")
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"Image file does not exist: {path}")
    with Image.open(path) as image:
        if image.format not in {"PNG", "JPEG"} or image.mode != "RGB" or image.size != (256, 256):
            raise ValueError("DSIFN service requires native RGB PNG/JPEG 256x256; no automatic conversion or resizing")
        image.load()
    return path


def preprocess(path: Path) -> torch.Tensor:
    path = validate_native_image(path)
    with Image.open(path) as image:
        tensor = TF.to_tensor(image)
    return TF.normalize(tensor, mean=[0.5] * 3, std=[0.5] * 3).unsqueeze(0)


def binary_mask_from_logits(logits: torch.Tensor) -> np.ndarray:
    if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (1, 2, 256, 256):
        raise ValueError("ChangeFormer DSIFN must return logits shaped (1,2,256,256)")
    if not logits.is_floating_point() or not torch.isfinite(logits).all():
        raise ValueError("Expected finite floating-point logits")
    return torch.argmax(logits, dim=1)[0].detach().cpu().numpy().astype(np.uint8)


def load_dsifn_state(model: torch.nn.Module, checkpoint: dict) -> dict:
    if not isinstance(checkpoint, dict) or "model_G_state_dict" not in checkpoint:
        raise ValueError("Expected the official DSIFN full checkpoint containing model_G_state_dict")
    state = checkpoint["model_G_state_dict"]
    if not isinstance(state, dict) or not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("model_G_state_dict must be a non-empty tensor mapping")
    current = model.state_dict()
    missing = sorted(set(current) - set(state))
    extra = sorted(set(state) - set(current))
    mismatch = [key for key in current if key in state and current[key].shape != state[key].shape]
    if missing or extra or mismatch:
        raise ValueError(f"Checkpoint/network mismatch: missing={missing}, unexpected={extra}, shape_mismatch={mismatch}")
    model.load_state_dict(state, strict=True)
    return {"strict": True, "loaded_tensor_count": len(current), "missing_keys": [],
            "unexpected_keys": [], "shape_mismatches": [],
            "unused_checkpoint_fields": sorted(set(checkpoint) - {"model_G_state_dict"})}


class MixedChangeDetector:
    def __init__(self, weight_path: Path, device: str = "auto"):
        torch.set_num_threads(int(os.environ.get("RS_NUM_THREADS", "4")))
        selected = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if selected not in {"cpu", "cuda", "cuda:0"}:
            raise ValueError("Device must be auto, cpu, cuda or cuda:0")
        self.device = torch.device("cuda:0" if selected == "cuda" else selected)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable. Set RS_DEVICE=cpu")
        self.weight_path = Path(weight_path).expanduser().resolve()
        if not self.weight_path.is_file():
            raise FileNotFoundError(self.weight_path)
        if EXPECTED_WEIGHT_SHA256 is not None:
            digest = hashlib.sha256()
            with self.weight_path.open("rb") as stream:
                for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                    digest.update(block)
            self.weight_sha256 = digest.hexdigest()
            if self.weight_sha256 != EXPECTED_WEIGHT_SHA256:
                raise ValueError("Weight is not the verified official DSIFN best checkpoint; LEVIR weights cannot be substituted for this task")
        else:
            self.weight_sha256 = None
        # The upstream sources use absolute 'models.*' imports. Separate MCP
        # processes isolate this namespace from other algorithms' model packages.
        existing = sys.modules.get("models")
        if existing is not None and not any(Path(p).resolve() == (SOURCE / "models").resolve() for p in getattr(existing, "__path__", [])):
            raise RuntimeError("Another algorithm already owns the 'models' package. Start this service in its own process")
        if str(SOURCE) not in sys.path:
            sys.path.insert(0, str(SOURCE))
        from models.ChangeFormer import ChangeFormerV6

        self.model = ChangeFormerV6(input_nc=3, output_nc=2, decoder_softmax=False, embed_dim=256)
        # The official full checkpoint contains a NumPy scalar in training
        # metadata, unsupported by torch 2.1's weights_only loader. Its exact
        # published-asset bytes are checked against the fixed SHA256 above
        # before deserialization; arbitrary checkpoints are never accepted.
        # Only model_G_state_dict is loaded; no optimizer/training is resumed.
        checkpoint = torch.load(self.weight_path, map_location="cpu", weights_only=False)
        self.loading = load_dsifn_state(self.model, checkpoint)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict_logits(self, image_before: Path, image_after: Path) -> torch.Tensor:
        before = preprocess(image_before).to(self.device)
        after = preprocess(image_after).to(self.device)
        return self.model(before, after)[-1]

    def detect(self, image_before: Path, image_after: Path) -> np.ndarray:
        return binary_mask_from_logits(self.predict_logits(image_before, image_after))

    def provenance(self) -> dict:
        import timm
        paths = ["models/ChangeFormer.py", "models/ChangeFormerBaseNetworks.py", "models/help_funcs.py", "models/pixel_shuffel_up.py"]
        return {"implementation": "unchanged algorithms/changeformer/models/ChangeFormer.py:ChangeFormerV6",
                "upstream_repository": "https://github.com/wgcban/ChangeFormer", "upstream_commit": UPSTREAM_COMMIT,
                "weight_release": "v0.1.0 DSIFN task best_ckpt.pt", "verified_weight_sha256": self.weight_sha256,
                "training_dataset": "DSIFN-CD", "task": "mixed_landcover_change", "target_class": 1,
                "labels": {"0": "no_change", "1": "DSIFN_defined_change"},
                "network": {"name": "ChangeFormerV6", "embed_dim": 256, "input_channels": 3, "output_classes": 2},
                "preprocessing": "native RGB256; torchvision ToTensor; mean=std=[0.5,0.5,0.5]; no resize/augmentation",
                "prediction": "last decoder output, then argmax over two logits", "checkpoint_loading": self.loading,
                "checkpoint_deserialization": "fixed verified official-asset SHA256 before torch.load(weights_only=False); legacy NumPy scalar metadata requires full-checkpoint decoding on torch 2.1",
                "torch": torch.__version__, "timm": timm.__version__, "cuda_runtime": torch.version.cuda,
                "num_threads": torch.get_num_threads(), "calibrated_confidence": False,
                "scope_limits": ["Binary DSIFN-defined change; no semantic class labels or land-cover transition types",
                                 "No independent mixed-domain accuracy claim from smoke tests"],
                "source_sha256": {str(path): hashlib.sha256((SOURCE / path).read_bytes()).hexdigest() for path in paths}}
