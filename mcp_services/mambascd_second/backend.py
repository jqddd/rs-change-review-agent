"""MambaSCD-Tiny SECOND semantic inference; official 7-class IDs preserved."""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import types

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
ALGORITHM = ROOT / "algorithms/mambascd"
VENDOR = ALGORITHM / "upstream"
WEIGHT_SHA256 = "836065516ceef09689fd3180d7aba8b8777523cb9c41b4e7ff982551d989ee4a"
MEAN = [123.675, 116.28, 103.53]
STD = [58.395, 57.12, 57.375]
LABELS = {"0": "background_or_unassigned", "1": "low_vegetation", "2": "non_vegetated_surface",
          "3": "tree", "4": "water", "5": "building", "6": "playground"}


class UnsupportedTritonPath:
    @staticmethod
    def apply(*args, **kwargs):
        raise RuntimeError("Triton is unavailable in this portable v3noz inference profile")


def import_network():
    """Keep official numerical source intact, bypass only the unused Triton import."""
    name = "changedetection.models.vmamba"
    if name in sys.modules:
        return sys.modules[name]
    sys.path.insert(0, str(VENDOR))
    # Establish real package parents without importing the numerical module yet.
    import changedetection.models
    source = VENDOR / "changedetection/models/vmamba.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    kept = []
    removed = 0
    for node in tree.body:
        if isinstance(node, ast.Try) and any(isinstance(sub, ast.ImportFrom) and sub.module == 'csm_triton'
                                            for sub in ast.walk(node)):
            removed += 1
        else:
            kept.append(node)
    if removed != 1:
        raise RuntimeError("Upstream Triton import changed; audit portable loader")
    tree.body = kept
    module = types.ModuleType(name)
    module.__file__ = str(source)
    module.__package__ = 'changedetection.models'
    module.CrossScanTriton = UnsupportedTritonPath
    module.CrossMergeTriton = UnsupportedTritonPath
    module.CrossScanTriton1b1 = UnsupportedTritonPath
    sys.modules[name] = module
    try:
        exec(compile(tree, str(source), 'exec'), module.__dict__)
        from algorithms.mambascd.portable_scan import TorchSelectiveScan
        module.SelectiveScanOflex = TorchSelectiveScan
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def strict_load(model, checkpoint):
    """Apply only the author's legacy-name mapping, then require every tensor."""
    from changedetection.checkpoints import extract_model_state_dict, _resolve_legacy_checkpoint_key
    source = extract_model_state_dict(checkpoint)
    current = model.state_dict()
    state, remapped = {}, []
    cache = {}
    for key, value in source.items():
        target = key if key in current else _resolve_legacy_checkpoint_key(key, current, cache)
        if target in state:
            raise ValueError(f"Checkpoint key mapping collision: {target}")
        if target != key:
            remapped.append({'source': key, 'target': target})
        state[target] = value
    missing, extra = sorted(set(current) - set(state)), sorted(set(state) - set(current))
    mismatch = [key for key in current if key in state and state[key].shape != current[key].shape]
    if missing or extra or mismatch:
        raise ValueError(f"Checkpoint incompatible: missing={missing}, unexpected={extra}, mismatched={mismatch}")
    model.load_state_dict(state, strict=True)
    return {'current_tensors': len(current), 'checkpoint_tensors': len(source), 'loaded_tensors': len(state),
            'missing_keys': [], 'unexpected_keys': [], 'shape_mismatches': [],
            'official_legacy_key_mapping_count': len(remapped),
            'official_legacy_key_mapping_sha256': hashlib.sha256(json.dumps(remapped, sort_keys=True).encode()).hexdigest()}


def semantic_masks_from_logits(output_cd, output_before, output_after):
    if tuple(output_cd.shape) != (1, 2, 512, 512):
        raise ValueError("MambaSCD must output CD logits (1,2,512,512)")
    if any(tuple(x.shape) != (1, 7, 512, 512) for x in (output_before, output_after)):
        raise ValueError("MambaSCD must preserve the official 7-class semantic heads")
    if not all(bool(torch.isfinite(x).all()) for x in (output_cd, output_before, output_after)):
        raise ValueError("MambaSCD returned nonfinite logits")
    mask = torch.argmax(output_cd, dim=1)[0]
    before = torch.argmax(output_before, dim=1)[0] * mask
    after = torch.argmax(output_after, dim=1)[0] * mask
    return {'mask': mask.cpu().numpy().astype(np.uint8),
            'semantic_before': before.cpu().numpy().astype(np.uint8),
            'semantic_after': after.cpu().numpy().astype(np.uint8)}


class SemanticChangeDetector:
    def __init__(self, weight_path: Path, device: str = 'auto'):
        torch.set_num_threads(int(os.environ.get('RS_NUM_THREADS', '4')))
        self.device = torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu') if device == 'auto'
                                   else ('cuda:0' if device == 'cuda' else device))
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable; set RS_DEVICE=cpu')
        self.weight_path = Path(weight_path).resolve()
        with self.weight_path.open('rb') as stream:
            self.weight_sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
        if self.weight_sha256 != WEIGHT_SHA256:
            raise ValueError('This profile requires the verified official MambaSCD-Tiny SECOND checkpoint; SHA256 differs')
        import_network()
        from changedetection.models.ChangeMambaSCD import ChangeMambaSCD
        self.model = ChangeMambaSCD(output_cd=2, output_clf=7, pretrained=None,
            patch_size=4, in_chans=3, num_classes=1000, depths=[2, 2, 4, 2], dims=96,
            ssm_d_state=1, ssm_ratio=2.0, ssm_dt_rank='auto', ssm_act_layer='silu',
            ssm_conv=3, ssm_conv_bias=False, ssm_drop_rate=0.0, ssm_init='v0',
            forward_type='v3noz', mlp_ratio=4.0, mlp_act_layer='gelu', mlp_drop_rate=0.0,
            gmlp=False, drop_path_rate=0.2, patch_norm=True, norm_layer='ln',
            downsample_version='v3', patchembed_version='v2', use_checkpoint=False)
        checkpoint = torch.load(self.weight_path, map_location='cpu', weights_only=True)
        self.loading = strict_load(self.model, checkpoint)
        self.model = self.model.to(self.device).eval()

    def preprocess(self, path: Path):
        from mcp_services.common import validate_image
        path = validate_image(str(path), 'image', input_size=(512, 512))
        with Image.open(path) as image:
            source = np.asarray(image, dtype=np.float32)
        normalized = np.empty_like(source, dtype=np.float32)
        for channel in range(3):
            normalized[..., channel] = (source[..., channel] - MEAN[channel]) / STD[channel]
        return torch.from_numpy(normalized.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def detect(self, image_before: Path, image_after: Path):
        output = self.model(self.preprocess(image_before), self.preprocess(image_after))
        return semantic_masks_from_logits(*output)

    def provenance(self):
        manifest = json.loads((ALGORITHM / 'source_manifest.json').read_text())
        return {'model': 'MambaSCD-Tiny', 'dataset': 'SECOND', 'torch': torch.__version__,
                'source_commit': manifest['commit'], 'checkpoint_loading': self.loading,
                'official_published_checkpoint_md5': 'd1c1d50267da8063b9caa56b63ff1396',
                'verified_checkpoint_sha256': self.weight_sha256,
                'scan_backend': 'inference-only pure PyTorch chunked affine prefix; not native selective_scan CUDA',
                'scan_reference': 'state-spaces/mamba selective_scan_ref; retained source and mathematical tests',
                'scan_chunk_size': 256, 'configuration': 'official vssm_tiny_224_0229flex, forward_type=v3noz, d_state=1',
                'semantic_head_channels': 7, 'semantic_labels': LABELS,
                'semantic_postprocessing': 'argmax head IDs preserved, then zero outside binary-change mask; changed class0 remains unassigned',
                'preprocessing': {'size': [512, 512], 'mean': MEAN, 'std': STD, 'resizing': False},
                'validation_boundary': 'portable scan verified against official PyTorch reference; whole-model native-CUDA equivalence not established'}
