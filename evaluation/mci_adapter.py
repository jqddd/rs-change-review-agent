"""Original MCI inference, full model resident, with a binary building view.

All numerical networks and forward methods come from Multi_change/model.
The only construction adaptation skips an initial ImageNet checkpoint read:
encoder_dict strictly overwrites every encoder tensor from MCI_model.pth.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from imageio.v2 import imread
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
PROFILE = "mci_original_full_resident"
DEFAULT_WEIGHT = ROOT / "Multi_change/models_ckpt/MCI_model.pth"
VOCAB_PATH = ROOT / "Multi_change/data/LEVIR_MCI/vocab.json"
MEAN = [0.39073 * 255, 0.38623 * 255, 0.32989 * 255]
STD = [0.15329 * 255, 0.14628 * 255, 0.13648 * 255]
INPUT_SIZE = (256, 256)
UPSTREAM_COMMIT = None


def source_record_mci():
    """Hash the adapter, the three original numerical modules, vocab and reference."""
    names = ("evaluation/mci_adapter.py", "Multi_change/predict.py",
             "Multi_change/model/model_encoder_att.py", "Multi_change/model/model_decoder.py",
             "Multi_change/model/segformer.py", "Multi_change/data/LEVIR_MCI/vocab.json")
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}


def validate_image(path):
    if not isinstance(path, (str, Path)) or not str(path).strip():
        raise ValueError("Image path must be non-empty")
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"Image file does not exist: {path}")
    try:
        with Image.open(path) as image:
            if image.format not in {"PNG", "JPEG"} or image.mode != "RGB" or image.size != INPUT_SIZE:
                raise ValueError(f"Expected PNG/JPEG RGB 256x256 without resizing: {path}")
            image.load()
    except OSError as exc:
        raise ValueError(f"Cannot decode image: {path}") from exc
    return path


def preprocess_image(path):
    """Preserve original imageio, float32 conversion and in-place channel arithmetic."""
    path = validate_image(path)
    array = np.asarray(imread(path), np.float32).transpose(2, 0, 1)
    for channel in range(3):
        array[channel, :, :] -= MEAN[channel]
        array[channel, :, :] /= STD[channel]
    return torch.FloatTensor(array).unsqueeze(0)


def building_mask_from_logits(logits):
    """Argmax all three classes first: 0 background, 1 road, 2 building."""
    if (not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (1, 3, 256, 256)
            or not logits.is_floating_point()):
        raise ValueError("MCI must return floating logits of shape (1,3,256,256)")
    values = logits.detach().cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("MCI returned non-finite logits")
    classes = np.argmax(values, axis=1)[0]
    return (classes == 2).astype(np.uint8)


def load_current_state(module, state, *, allow_checkpoint_extras=False):
    """Require every current tensor; extras exactly mirror original strict=False."""
    if not isinstance(state, dict) or not state or not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("Expected a non-empty tensor state_dict")
    current = module.state_dict()
    missing = sorted(set(current) - set(state))
    extra = sorted(set(state) - set(current))
    if missing:
        raise ValueError("Checkpoint is missing current tensors: " + ", ".join(missing))
    if extra and not allow_checkpoint_extras:
        raise ValueError("Unexpected checkpoint tensors: " + ", ".join(extra))
    mismatch = [key for key in current if state[key].shape != current[key].shape]
    if mismatch:
        raise ValueError("Checkpoint tensor shape mismatch: " + ", ".join(mismatch))
    # No current model tensor may remain randomly initialized.
    module.load_state_dict({key: state[key] for key in current}, strict=True)
    return {"current_tensor_count": len(current), "loaded_tensor_count": len(current),
            "missing_keys": [], "ignored_checkpoint_keys": extra,
            "ignored_checkpoint_tensor_count": len(extra),
            "ignored_checkpoint_elements": sum(state[key].numel() for key in extra),
            "ignored_checkpoint_key_roots": dict(sorted(Counter(key.split('.')[0] for key in extra).items()))}


class _MCIComponents(nn.Module):
    def __init__(self, encoder, encoder_trans, decoder):
        super().__init__()
        self.encoder = encoder
        self.encoder_trans = encoder_trans
        self.decoder = decoder

    def forward(self, image_a, image_b):
        feat_a, feat_b = self.encoder(image_a, image_b)
        # Preserve the original full encoder_trans forward, including caption neck.
        _, _, logits = self.encoder_trans(feat_a, feat_b)
        return logits


def build_components(word_vocab):
    """Build the original modules without the redundant ImageNet initialization."""
    from Multi_change.model.model_encoder_att import Encoder, AttentiveEncoder
    from Multi_change.model.segformer import Segformer_baseline, mit_b1
    from Multi_change.model.model_decoder import DecoderTransformer

    encoder = Encoder.__new__(Encoder)
    nn.Module.__init__(encoder)
    encoder.network = "segformer-mit_b1"
    backbone = Segformer_baseline.__new__(Segformer_baseline)
    nn.Module.__init__(backbone)
    backbone.segformer = mit_b1()
    encoder.cnn = backbone
    encoder.fine_tune()
    encoder_trans = AttentiveEncoder(train_stage=None, n_layers=3, feature_size=[16, 16, 512],
                                    heads=8, dropout=0.1)
    decoder = DecoderTransformer(encoder_dim=512, feature_dim=512, vocab_size=len(word_vocab),
                                 max_lengths=41, word_vocab=word_vocab, n_head=8,
                                 n_layers=1, dropout=0.1)
    return _MCIComponents(encoder, encoder_trans, decoder)


class MCI:
    """Frozen original full-resident MCI, exposing only building detection here."""
    def __init__(self, weight_path=DEFAULT_WEIGHT, device="cuda"):
        self.profile = PROFILE
        self.upstream_commit = UPSTREAM_COMMIT
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index not in (None, 0):
            raise ValueError("Original MCI positional embeddings use default CUDA; this profile requires cuda:0")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for original MCI inference; no CPU fallback")
        torch.cuda.set_device(0)
        self.weight_path = Path(weight_path).expanduser().resolve()
        if not self.weight_path.is_file():
            raise FileNotFoundError(self.weight_path)
        with VOCAB_PATH.open(encoding="utf-8") as handle:
            self.word_vocab = json.load(handle)
        checkpoint = torch.load(self.weight_path, map_location="cpu", weights_only=True)
        required = {"encoder_dict", "encoder_trans_dict", "decoder_dict"}
        if not isinstance(checkpoint, dict) or set(checkpoint) != required:
            raise ValueError("Expected the three official MCI checkpoint state dictionaries")
        components = build_components(self.word_vocab)
        loading = {
            "encoder": load_current_state(components.encoder, checkpoint["encoder_dict"]),
            "encoder_trans": load_current_state(components.encoder_trans, checkpoint["encoder_trans_dict"],
                                                allow_checkpoint_extras=True),
            "decoder": load_current_state(components.decoder, checkpoint["decoder_dict"]),
        }
        self.model = components.to(self.device).eval()
        self.configuration = {
            "profile": PROFILE, "trained_on": "LEVIR-MCI", "target_object": "building",
            "network": "segformer-mit_b1", "encoder_dim": 512, "feat_size": 16,
            "n_layers": 3, "n_heads": 8, "dropout": 0.1,
            "decoder_n_layers": 1, "feature_dim": 512, "max_length": 41,
            "vocab_size": len(self.word_vocab), "input_size": [256, 256],
            "normalization": {"range_before": [0, 255], "mean": MEAN, "std": STD,
                              "arithmetic": "imageio RGB -> float32 CHW -> in-place channel subtract/divide"},
            "prediction": "numpy argmax over original three logits, then class==2; class1 road remains negative",
            "resize": False, "postprocessing": False, "gradient_tracking": False,
            "resident_modules": ["encoder", "encoder_trans", "caption_decoder"],
            "timed_forward": "Original encoder.forward and complete encoder_trans.forward; caption decoder.sample is not called; no mask saving",
            "checkpoint_loading": loading,
            "initialization_adaptation": "Skip redundant ImageNet init because every current encoder tensor is strictly replaced by encoder_dict",
            "checkpoint_extras_note": "Extra encoder_trans checkpoint keys are ignored exactly as original predict.py strict=False; all current keys must load with matching shapes",
            "provenance_note": "Local original MCI numerical source and official supplied weight; exact checkpoint training-code revision is unverified",
        }

    @torch.inference_mode()
    def detect(self, path_a, path_b):
        image_a = preprocess_image(path_a).to(self.device)
        image_b = preprocess_image(path_b).to(self.device)
        return building_mask_from_logits(self.model(image_a, image_b))
