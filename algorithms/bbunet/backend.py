"""Pinned official task-checkpoint loader; no training or online model retrieval."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROFILE_PATH = Path(__file__).with_name('checkpoint.json')
DEFAULT_BANDS = ['B01','B02','B03','B04','B05','B06','B07','B08','B8A','B09','B11','B12']
_cache = {}


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checkpoint_profile(*, require_available=False):
    profile = json.loads(PROFILE_PATH.read_text(encoding='utf-8')) if PROFILE_PATH.is_file() else {
        'bands':DEFAULT_BANDS, 'input_size':[256,256], 'available':False,
        'reason':'Official task checkpoint not yet installed; no random-weight fallback.'}
    filename = profile.get('filename')
    selected = os.environ.get('RS_WEIGHT_PATH')
    path = Path(selected).expanduser() if selected else ROOT/'RS-Weight/bbunet'/str(filename or 'missing-official-task-weight.pt')
    if not path.is_absolute():
        raise ValueError('RS_WEIGHT_PATH must be an absolute local path')
    profile['path'] = str(path.resolve())
    profile['available'] = bool(path.is_file() and profile.get('sha256') and profile.get('model_hparams'))
    if profile.get('model_hparams'):
        params = profile['model_hparams']
        if (params.get('MODEL')!='bbunet' or params.get('ENCODER')!='resnet18'
                or params.get('N_CLASSES')!=1 or params.get('IMAGE_SIZE')!=256
                or profile.get('bands')!=params.get('BANDS') or profile.get('input_size')!=[256,256]):
            raise ValueError('Checkpoint profile and pinned single-channel BBUnet task hparams are inconsistent')
    if require_available and not profile['available']:
        raise ValueError('Official BBUnet task checkpoint/profile unavailable. See algorithms/bbunet/README.md; no backbone or random-weight fallback.')
    return profile


class BBUnetBackend:
    def __init__(self, profile, requested_device):
        import torch
        from algorithms.bbunet.model import build_model

        if requested_device not in {'auto','cpu','cuda','cuda:0'}:
            raise ValueError('RS_DEVICE must be auto, cpu, cuda or cuda:0')
        if requested_device.startswith('cuda') and not torch.cuda.is_available():
            raise ValueError('CUDA was requested but is unavailable; explicitly use RS_DEVICE=cpu')
        self.device = 'cuda:0' if requested_device != 'cpu' and torch.cuda.is_available() else 'cpu'
        self.profile = profile
        path = Path(profile['path'])
        if file_sha256(path) != profile['sha256']:
            raise ValueError('BBUnet task checkpoint SHA256 mismatch; the pinned task weights must not be replaced with encoder weights')
        # Only the pinned, source-audited author checkpoint can use legacy pickle.
        # Converted tensor-only artifacts use PyTorch's restricted weights-only loader.
        safe = profile.get('serialization') == 'tensor_state_dict'
        checkpoint = torch.load(path, map_location='cpu', weights_only=safe)
        state = checkpoint if safe else checkpoint['state_dict']
        self.model = build_model(profile['model_hparams'])
        loaded = self.model.load_state_dict(state, strict=True)
        if loaded.missing_keys or loaded.unexpected_keys:
            raise ValueError('Incomplete BBUnet state_dict')
        self.model.eval().to(self.device)
        self.parameters = sum(parameter.numel() for parameter in self.model.parameters())
        if self.device == 'cpu':
            torch.set_num_threads(1)

    def predict(self, before, after, terrain):
        import torch
        values = [torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).unsqueeze(0).to(self.device)
                  for array in (before, after, terrain)]
        with torch.inference_mode():
            logits = self.model(*values)
            if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (1,1,*before.shape[-2:]):
                raise RuntimeError('Official BBUnet must return one BCHW logit channel matching the input grid')
            result = torch.sigmoid(logits)[0,0].float().cpu().numpy()
        if not np.isfinite(result).all() or np.any((result < 0) | (result > 1)):
            raise RuntimeError('BBUnet produced invalid probability values')
        return result

    def provenance(self):
        return {'algorithm':'BBUnet','device':self.device,'parameters':self.parameters,
                'checkpoint_path':self.profile['path'],'checkpoint_sha256':self.profile['sha256'],
                'state_dict_strict':True,'random_weight_fallback':False,
                'upstream':self.profile.get('upstream'),'model_hparams':self.profile['model_hparams']}


def get_backend():
    profile = checkpoint_profile(require_available=True)
    device = os.environ.get('RS_DEVICE','auto')
    key = (profile['path'],profile['sha256'],device)
    if key not in _cache:
        _cache[key] = BBUnetBackend(profile,device)
    return _cache[key]
