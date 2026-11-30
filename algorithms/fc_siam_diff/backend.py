"""Offline FC-Siam-diff loader for a pinned published OSCD task state_dict."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
PROFILE_PATH=Path(__file__).with_name('checkpoint.json')
_cache={}


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def checkpoint_profile():
    profile=json.loads(PROFILE_PATH.read_text(encoding='utf-8'))
    path=Path(os.environ.get('RS_WEIGHT_PATH',str(ROOT/'RS-Weight/fc_siam_diff'/profile['filename'])))
    if not path.is_absolute():
        raise ValueError('RS_WEIGHT_PATH must be an absolute local path to the pinned state_dict')
    profile.update(path=str(path.resolve()),available=path.is_file())
    return profile


class FCSiamDiffBackend:
    def __init__(self,profile,requested_device):
        import torch
        from .vendor.siamunet_diff import SiamUnet_diff
        if requested_device not in {'cpu','cuda','cuda:0','auto'}:
            raise ValueError('RS_DEVICE must be auto/cpu/cuda/cuda:0')
        if requested_device.startswith('cuda') and not torch.cuda.is_available():
            raise ValueError('CUDA was requested but is unavailable; explicitly choose CPU')
        self.device='cuda:0' if requested_device!='cpu' and torch.cuda.is_available() else 'cpu'
        self.profile=profile
        if not profile['available'] or sha256(profile['path'])!=profile['sha256']:
            raise ValueError('Published OSCD 13-band task checkpoint missing or SHA256 mismatched; no random-weight fallback')
        source=Path(__file__).with_name('vendor')/'siamunet_diff.py'
        if sha256(source)!=profile['upstream']['architecture_sha256']:
            raise ValueError('Pinned FC-Siam-diff architecture source hash mismatch')
        state=torch.load(profile['path'],map_location='cpu',weights_only=True)
        if len(state)!=profile['tensor_count'] or tuple(state['conv11.weight'].shape)!=(16,13,3,3):
            raise ValueError('Checkpoint does not match published 13-channel task architecture')
        self.model=SiamUnet_diff(13,2)
        self.model.load_state_dict(state,strict=True)
        self.model.eval().to(self.device)
        self.parameters=sum(p.numel() for p in self.model.parameters())
        if self.device=='cpu':
            torch.set_num_threads(1)

    def predict(self,before,after):
        import torch
        tensors=[torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32)).unsqueeze(0).to(self.device) for x in (before,after)]
        with torch.inference_mode():
            log_probability=self.model(*tensors)
            if tuple(log_probability.shape)!=(1,2,96,96) or not torch.isfinite(log_probability).all():
                raise RuntimeError('Expected finite two-channel log-softmax output on 96x96 crop')
            probabilities=log_probability.exp()
            if not torch.allclose(probabilities.sum(dim=1),torch.ones_like(probabilities[:,0]),atol=1e-5,rtol=1e-5):
                raise RuntimeError('Published FC-Siam-diff output is not normalized log-probability')
            probability=probabilities[0,1].cpu().numpy().astype(np.float32)
            labels=log_probability.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        return {'probability':probability,'labels':labels}

    def provenance(self):
        return {'algorithm':'FC-Siam-diff','configuration':self.profile['configuration'],
            'device':self.device,'checkpoint_path':self.profile['path'],'checkpoint_sha256':self.profile['sha256'],
            'state_dict_strict':True,'runtime_weights_only':True,'random_weight_fallback':False,
            'parameters':self.parameters,'upstream':self.profile['upstream']}


def get_backend():
    profile=checkpoint_profile();device=os.environ.get('RS_DEVICE','auto')
    key=(profile['path'],profile['sha256'],device)
    if key not in _cache:
        _cache[key]=FCSiamDiffBackend(profile,device)
    return _cache[key]
