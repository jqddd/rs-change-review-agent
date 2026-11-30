"""Inference-only Forest-Chat FC-Supervised Forest-Change checkpoint adapter.

The full encoder/neck/decoder checkpoint is validated. Caption inference is not
exposed: the upstream repository does not publish its generated word-index map,
so decoder dimensions come from its checkpoint tensors without inventing tokens.
"""
from __future__ import annotations

import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import types

import numpy as np
from PIL import Image
from imageio.v2 import imread
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MEAN = [0.2267 * 255, 0.29982 * 255, 0.22058 * 255]
STD = [0.0923 * 255, 0.06658 * 255, 0.05681 * 255]
WEIGHT_SHA256 = "15e9b59706654d93990479078f5a1f2243617efa8891022643436856814c849c"
UPSTREAM_REVISION = "9df0cd3b13ab281e6db292947e4499b9c26f11b8"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_image(path):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"Image file does not exist: {path}")
    with Image.open(path) as image:
        if image.format not in {"PNG", "JPEG"} or image.mode != "RGB" or image.size != (256, 256):
            raise ValueError("Forest-Change expects native RGB PNG/JPEG 256x256; no automatic resizing or conversion")
        image.load()
    return path


def preprocess_image(path):
    values = np.asarray(imread(validate_image(path)), np.float32).transpose(2, 0, 1)
    for channel in range(3):
        values[channel] -= MEAN[channel]
        values[channel] /= STD[channel]
    return torch.FloatTensor(values).unsqueeze(0)


def binary_mask_from_logits(logits):
    if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (1, 2, 256, 256):
        raise ValueError("Forest-Change must return floating logits (1,2,256,256), not LEVIR road/building logits")
    if not logits.is_floating_point():
        raise ValueError("Expected floating logits")
    values = logits.detach().cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("Forest-Change returned non-finite logits")
    return np.argmax(values, axis=1)[0].astype(np.uint8)


def load_current_state(module, state, allow_extras=False):
    if not isinstance(state, dict) or not state or not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("Expected a non-empty tensor state dictionary")
    current = module.state_dict()
    missing, extras = sorted(set(current) - set(state)), sorted(set(state) - set(current))
    mismatched = [key for key in current if key in state and state[key].shape != current[key].shape]
    if missing or mismatched or (extras and not allow_extras):
        raise ValueError(f"Checkpoint mismatch: missing={missing}, shapes={mismatched}, unexpected_count={len(extras)}")
    module.load_state_dict({key: state[key] for key in current}, strict=True)
    return {"current_tensor_count": len(current), "loaded_tensor_count": len(current),
            "missing_keys": [], "ignored_checkpoint_tensor_count": len(extras),
            "ignored_checkpoint_key_roots": dict(Counter(key.split('.')[0] for key in extras)),
            "ignored_checkpoint_keys_sha256": hashlib.sha256(json.dumps(extras).encode()).hexdigest()}


def _initialization_unavailable(*args, **kwargs):
    raise RuntimeError("ImageNet initialization helpers are not used by this full task-checkpoint inference service")


def load_segformer_module():
    source = HERE / "vendor/segformer.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    required = {("mmcv.runner", "load_checkpoint"), ("mmseg.utils", "get_root_logger")}
    removed, retained = [], []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module in {item[0] for item in required}:
            keys = [(node.module, alias.name) for alias in node.names]
            if len(keys) != 1 or keys[0] not in required or node.names[0].asname:
                raise RuntimeError("Upstream initialization imports changed; audit required")
            removed.extend(keys)
        else:
            retained.append(node)
    if set(removed) != required or len(removed) != 2:
        raise RuntimeError("Expected exactly two initialization-only OpenMMLab imports")
    tree.body = retained
    module = types.ModuleType("algorithms.forest_change.vendor.segformer_inference")
    module.__file__ = str(source)
    module.load_checkpoint = module.get_root_logger = _initialization_unavailable
    exec(compile(tree, str(source), "exec"), module.__dict__)
    return module


def position_embedding(self, x, suffix=""):
    # Preserve upstream arithmetic, replacing only module-global DEVICE lookup.
    batch, _, h, w = x.shape
    pos_h, pos_w = torch.arange(h, device=x.device), torch.arange(w, device=x.device)
    embed_h = getattr(self, "w_embedding" + suffix)(pos_h)
    embed_w = getattr(self, "h_embedding" + suffix)(pos_w)
    position = torch.cat([embed_w.unsqueeze(0).repeat(h, 1, 1), embed_h.unsqueeze(1).repeat(1, w, 1)], dim=-1)
    return x + position.permute(2, 0, 1).unsqueeze(0).repeat(batch, 1, 1, 1)


def position_embedding_cd(self, x):
    return position_embedding(self, x, "_CD")


class Components(nn.Module):
    def __init__(self, encoder, neck, decoder):
        super().__init__()
        self.encoder, self.encoder_trans, self.decoder = encoder, neck, decoder

    def forward(self, a, b):
        features_a, features_b = self.encoder(a, b)
        _, _, logits = self.encoder_trans(features_a, features_b)
        return logits


class ForestChangeDetector:
    def __init__(self, weight_path: Path, device: str = "auto"):
        if device not in {"auto", "cpu", "cuda", "cuda:0"}:
            raise ValueError("device must be auto, cpu, cuda or cuda:0")
        self.weight_path = Path(weight_path).expanduser().resolve()
        self.weight_sha256 = sha256(self.weight_path)
        if self.weight_sha256 != WEIGHT_SHA256:
            raise ValueError("This profile requires the official Forest-Change task checkpoint; checksum differs")
        selected = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.device = torch.device("cuda:0" if selected == "cuda" else selected)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA explicitly requested but unavailable; use device=cpu")
        torch.set_num_threads(int(os.environ.get("RS_NUM_THREADS", "4")))
        # The published, exact-hash verified checkpoint also pickles Adam,
        # StepLR and NumPy metric scalars. PyTorch 2.1 weights_only cannot read
        # those. Full pickle loading is restricted to this immutable SHA256.
        checkpoint = torch.load(self.weight_path, map_location="cpu", weights_only=False)
        required = {"encoder_dict", "encoder_trans_dict", "decoder_dict"}
        if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
            raise ValueError("Expected three Forest-Chat full task component state dictionaries")
        self.unused_metadata_keys = sorted(set(checkpoint) - required)
        from .vendor.model_encoder_att import Encoder, AttentiveEncoder, get_backbone_dims
        from .vendor.model_decoder import DecoderTransformer
        segformer = load_segformer_module()
        encoder = Encoder.__new__(Encoder)
        nn.Module.__init__(encoder)
        encoder.network = "segformer-mit_b1"
        backbone = segformer.Segformer_baseline.__new__(segformer.Segformer_baseline)
        nn.Module.__init__(backbone)
        backbone.segformer = segformer.mit_b1()
        encoder.cnn = backbone
        encoder.fine_tune()
        neck = AttentiveEncoder(train_stage=None, n_layers=3, feature_size=[16, 16, 512], heads=8,
                               num_classes=2, dims=get_backbone_dims(encoder.network), dropout=0.1)
        neck.add_pos_embedding = types.MethodType(position_embedding, neck)
        neck.add_pos_embedding_CD = types.MethodType(position_embedding_cd, neck)
        decoder_state = checkpoint["decoder_dict"]
        vocab_size, feature_dim = decoder_state["vocab_embedding.weight"].shape
        max_length = decoder_state["position_encoding.pe"].shape[0]
        if feature_dim != 512:
            raise ValueError("Unexpected Forest-Change decoder feature dimension")
        decoder = DecoderTransformer(encoder_dim=512, feature_dim=512, vocab_size=vocab_size,
            max_lengths=max_length, word_vocab=None, n_head=8, n_layers=1, dropout=0.1)
        self.loading = {"encoder": load_current_state(encoder, checkpoint["encoder_dict"]),
                        "encoder_trans": load_current_state(neck, checkpoint["encoder_trans_dict"], allow_extras=True),
                        "decoder": load_current_state(decoder, decoder_state)}
        self.decoder_dimensions = {"vocab_size": vocab_size, "max_length": max_length, "word_index_mapping": "not required or supplied; caption inference disabled"}
        self.model = Components(encoder, neck, decoder).to(self.device).eval()

    @torch.inference_mode()
    def predict_logits(self, image_before: Path, image_after: Path):
        return self.model(preprocess_image(image_before).to(self.device), preprocess_image(image_after).to(self.device))

    def detect(self, image_before: Path, image_after: Path):
        return binary_mask_from_logits(self.predict_logits(image_before, image_after))

    def provenance(self):
        return {"implementation": "Forest-Chat FC-Supervised original numerical modules",
                "upstream_repository": "https://github.com/JamesBrockUoB/ForestChat", "upstream_revision": UPSTREAM_REVISION,
                "training_dataset": "Forest-Change", "num_classes": 2,
                "labels": {"0": "no_change", "1": "forest_cover_change"},
                "target_definition": "Forest-Change source primarily labels tropical/subtropical forest-cover loss; recovery and arbitrary forest change types are not independently validated",
                "preprocessing": {"mean": MEAN, "std": STD, "method": "imageio RGB -> float32 CHW -> in-place channel subtract/divide; no resize"},
                "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                "weight_sha256": self.weight_sha256, "checkpoint_loading": self.loading,
                "checkpoint_deserialization": "full official checkpoint accepted only after exact SHA256 verification; optimizer/scheduler/metric objects not used or exposed",
                "unused_checkpoint_metadata_keys": self.unused_metadata_keys,
                "prediction": "argmax over two original task logits", "num_threads": torch.get_num_threads(),
                "resident_modules": ["encoder", "encoder_trans", "caption_decoder"],
                "caption_inference": False, "decoder_metadata": self.decoder_dimensions,
                "compatibility_adaptations": ["Device-safe positional indices bound only to this neck instance",
                    "Redundant ImageNet initialization skipped because every current encoder tensor is strictly replaced by full task weights",
                    "Only two unused OpenMMLab initialization imports removed from loaded AST; unavailable helpers raise if called; numerical source files preserved",
                    "Caption decoder shape inferred from its checkpoint solely for strict validation/residency; no word-index map invented"],
                "spatial_scope": "Source RGB around 30 m/pixel, 480 crops resized by publisher to 256; no sub-metre single-tree claim",
                "source_sha256": {name: sha256(HERE / "vendor" / name)
                                  for name in json.loads((HERE / "UPSTREAM.json").read_text())["files_sha256"]}}
