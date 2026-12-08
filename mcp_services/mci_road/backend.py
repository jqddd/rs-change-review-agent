"""MCI road inference with device-safe positional indices and original networks.

The original SegFormer file imports two OpenMMLab helpers used only for loading
an ImageNet initialization. That initialization is deliberately skipped because
the full MCI checkpoint strictly replaces every current encoder tensor. We load
the original file after removing just those two import statements, and replace
the unused helper names with traps. No network/forward statements are changed;
we do not install fake mmcv/mmseg packages into the environment or sys.modules.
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
import torch
from torch import nn
from imageio.v2 import imread

ROOT = Path(__file__).resolve().parents[2]
MEAN = [0.39073 * 255, 0.38623 * 255, 0.32989 * 255]
STD = [0.15329 * 255, 0.14628 * 255, 0.13648 * 255]


def _initialization_not_available(*args, **kwargs):
    raise RuntimeError("ImageNet initialization/training helpers are unavailable in this inference-only MCI service")


def load_segformer_module():
    """Remove only unused checkpoint-initialization imports; preserve network AST."""
    source = ROOT / "Multi_change/model/segformer.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    removed = []
    body = []
    expected = {("mmseg.utils", "get_root_logger"), ("mmcv.runner", "load_checkpoint")}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module in {"mmseg.utils", "mmcv.runner"}:
            keys = [(node.module, alias.name) for alias in node.names]
            if len(keys) != 1 or keys[0] not in expected or node.names[0].asname:
                raise RuntimeError("Upstream OpenMMLab import changed; audit this inference adapter before use")
            removed.extend(keys)
        else:
            body.append(node)
    if set(removed) != expected or len(removed) != 2:
        raise RuntimeError("Expected exactly two initialization-only OpenMMLab imports")
    tree.body = body
    module = types.ModuleType("mcp_services.mci_road.segformer_numerical")
    module.__file__ = str(source)
    module.get_root_logger = _initialization_not_available
    module.load_checkpoint = _initialization_not_available
    exec(compile(tree, str(source), "exec"), module.__dict__)
    return module


def add_pos_embedding(self, x):
    batch, c, h, w = x.shape
    pos_h = torch.arange(h, device=x.device)
    pos_w = torch.arange(w, device=x.device)
    embed_h = self.w_embedding(pos_h)
    embed_w = self.h_embedding(pos_w)
    pos_embedding = torch.cat([embed_w.unsqueeze(0).repeat(h, 1, 1),
                               embed_h.unsqueeze(1).repeat(1, w, 1)], dim=-1)
    pos_embedding = pos_embedding.permute(2, 0, 1).unsqueeze(0).repeat(batch, 1, 1, 1)
    return x + pos_embedding


def add_pos_embedding_cd(self, x):
    batch, c, h, w = x.shape
    pos_h = torch.arange(h, device=x.device)
    pos_w = torch.arange(w, device=x.device)
    embed_h = self.w_embedding_CD(pos_h)
    embed_w = self.h_embedding_CD(pos_w)
    pos_embedding = torch.cat([embed_w.unsqueeze(0).repeat(h, 1, 1),
                               embed_h.unsqueeze(1).repeat(1, w, 1)], dim=-1)
    pos_embedding = pos_embedding.permute(2, 0, 1).unsqueeze(0).repeat(batch, 1, 1, 1)
    return x + pos_embedding


def road_mask_from_logits(logits):
    if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (1, 3, 256, 256):
        raise ValueError("Expected original MCI logits of shape (1,3,256,256)")
    values = logits.detach().cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("MCI returned non-finite logits")
    return (np.argmax(values, axis=1)[0] == 1).astype(np.uint8)


def load_current_state(module, state, allow_extras=False):
    current = module.state_dict()
    if not isinstance(state, dict) or not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("Expected a non-empty tensor state dictionary")
    missing = set(current) - set(state)
    extras = set(state) - set(current)
    mismatched = [key for key in current if key in state and state[key].shape != current[key].shape]
    if missing or mismatched or (extras and not allow_extras):
        raise ValueError(f"Invalid checkpoint: missing={sorted(missing)}, shape_mismatch={mismatched}, unexpected_count={len(extras)}")
    module.load_state_dict({key: state[key] for key in current}, strict=True)
    return {"current_tensor_count": len(current), "loaded_tensor_count": len(current),
            "missing_keys": [], "ignored_checkpoint_tensor_count": len(extras),
            "ignored_checkpoint_key_roots": dict(Counter(key.split('.')[0] for key in sorted(extras)))}


class Components(nn.Module):
    def __init__(self, encoder, encoder_trans, decoder):
        super().__init__()
        self.encoder, self.encoder_trans, self.decoder = encoder, encoder_trans, decoder

    def forward(self, a, b):
        feat_a, feat_b = self.encoder(a, b)
        _, _, logits = self.encoder_trans(feat_a, feat_b)
        return logits


class RoadDetector:
    def __init__(self, weight_path: Path, device: str = "auto"):
        from Multi_change.model.model_encoder_att import Encoder, AttentiveEncoder
        from Multi_change.model.model_decoder import DecoderTransformer
        segformer = load_segformer_module()
        selected = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.device = torch.device("cuda:0" if selected == "cuda" else selected)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable. Use RS_DEVICE=cpu")
        torch.set_num_threads(int(os.environ.get("RS_NUM_THREADS", "4")))
        self.weight_path = Path(weight_path).resolve()
        vocab_path = ROOT / "Multi_change/data/LEVIR_MCI/vocab.json"
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        self.words = {index: word for word, index in vocab.items()}
        checkpoint = torch.load(self.weight_path, map_location="cpu", weights_only=True)
        required = {"encoder_dict", "encoder_trans_dict", "decoder_dict"}
        if not isinstance(checkpoint, dict) or set(checkpoint) != required:
            raise ValueError("MCI weight must contain the three official component state dictionaries")

        encoder = Encoder.__new__(Encoder)
        nn.Module.__init__(encoder)
        encoder.network = "segformer-mit_b1"
        backbone = segformer.Segformer_baseline.__new__(segformer.Segformer_baseline)
        nn.Module.__init__(backbone)
        backbone.segformer = segformer.mit_b1()
        encoder.cnn = backbone
        encoder.fine_tune()
        neck = AttentiveEncoder(train_stage=None, n_layers=3, feature_size=[16, 16, 512], heads=8, dropout=0.1)
        # Instance-only device adaptation; the original classes/files are untouched.
        neck.add_pos_embedding = types.MethodType(add_pos_embedding, neck)
        neck.add_pos_embedding_CD = types.MethodType(add_pos_embedding_cd, neck)
        decoder = DecoderTransformer(encoder_dim=512, feature_dim=512, vocab_size=len(vocab),
            max_lengths=41, word_vocab=vocab, n_head=8, n_layers=1, dropout=0.1)
        self.loading = {"encoder": load_current_state(encoder, checkpoint["encoder_dict"]),
                        "encoder_trans": load_current_state(neck, checkpoint["encoder_trans_dict"], True),
                        "decoder": load_current_state(decoder, checkpoint["decoder_dict"])}
        self.model = Components(encoder, neck, decoder).to(self.device).eval()

    def preprocess(self, path: Path):
        from mcp_services.common import validate_image
        validated = validate_image(str(path), "image")
        values = np.asarray(imread(validated), np.float32).transpose(2, 0, 1)
        for channel in range(3):
            values[channel] -= MEAN[channel]
            values[channel] /= STD[channel]
        # The author's Dataset returns imgA.copy(), then DataLoader stacks a
        # contiguous NCHW batch. Preserve that layout as well as pixel values;
        # a transposed NumPy view otherwise selects a different CUDA path.
        return torch.FloatTensor(values).unsqueeze(0).contiguous().to(self.device)

    @torch.inference_mode()
    def predict_logits(self, image_before: Path, image_after: Path):
        return self.model(self.preprocess(image_before), self.preprocess(image_after))

    def detect(self, image_before: Path, image_after: Path):
        return road_mask_from_logits(self.predict_logits(image_before, image_after))

    @torch.inference_mode()
    def describe(self, before, after):
        a, b = self.model.encoder(self.preprocess(before), self.preprocess(after))
        x1, x2, _ = self.model.encoder_trans(a, b)
        decoder = self.model.decoder
        # The original greedy sampler constructs its four index/mask tensors on
        # CUDA unconditionally. Keep its operations on the feature device.
        features = decoder.LN(decoder.Conv1(torch.cat((x1, x2), dim=1))).flatten(2).permute(2, 0, 1)
        length = decoder.max_lengths
        vocab = decoder.word_vocab
        tokens = torch.zeros((1, length), dtype=torch.long, device=features.device)
        tokens[0, 0] = vocab["<START>"]
        attention = torch.triu(torch.full((length, length), float("-inf"), device=features.device), diagonal=1)
        special = {vocab[key] for key in ("<START>", "<END>", "<NULL>")}
        words = []
        for step in range(length):
            inputs = decoder.position_encoding(decoder.vocab_embedding(tokens).transpose(1, 0))
            output = decoder.transformer(inputs, features, tgt_mask=attention,
                                         tgt_key_padding_mask=tokens == vocab["<NULL>"])
            index = int(decoder.wdc(decoder.dropout(output))[step, 0].argmax())
            if index == vocab["<END>"]:
                break
            if index not in special:
                words.append(self.words[index])
            if step + 1 < length:
                tokens[0, step + 1] = index
        return " ".join(words)

    def provenance(self):
        source_paths = ["Multi_change/model/model_encoder_att.py", "Multi_change/model/model_decoder.py",
                        "Multi_change/model/segformer.py", "Multi_change/data/LEVIR_MCI/vocab.json"]
        return {"implementation": "original MCI networks with inference-only construction adapter",
                "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                "training_dataset": "LEVIR-MCI", "target_class": 1,
                "original_classes": {"0": "background", "1": "road", "2": "building"},
                "prediction": "numpy argmax over all three original logits, then class==1",
                "preprocessing": {"mean": MEAN, "std": STD, "method": "imageio RGB -> float32 CHW -> in-place channel subtract/divide; contiguous NCHW as original Dataset/DataLoader; no resize"},
                "resident_modules": ["encoder", "encoder_trans", "caption_decoder"],
                "caption_inference": False, "num_threads": torch.get_num_threads(),
                "checkpoint_loading": self.loading,
                "compatibility_adaptations": ["Instance-only positional index placement uses input device, preserving original embedding arithmetic",
                    "Skipped redundant ImageNet initialization; every current encoder tensor strictly loaded from MCI weight",
                    "Exactly two unused OpenMMLab initialization imports removed from loaded AST; unavailable helper names raise if called; network code unchanged"],
                "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in source_paths}}
