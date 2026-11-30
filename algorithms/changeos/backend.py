"""Offline hash-pinned TorchScript inference and author-equivalent object voting."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from skimage.measure import label

ROOT=Path(__file__).resolve().parents[2]
PROFILE_PATH=Path(__file__).with_name('checkpoint.json')
_cache={}


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def checkpoint_profile(require_available=False):
    profile=json.loads(PROFILE_PATH.read_text(encoding='utf-8'))
    value=os.environ.get('RS_WEIGHT_PATH')
    path=Path(value).expanduser() if value else ROOT/'RS-Weight/changeos'/profile['filename']
    if not path.is_absolute():
        raise ValueError('RS_WEIGHT_PATH must be absolute')
    profile['path']=str(path.resolve())
    profile['available']=path.is_file() and path.stat().st_size==profile['bytes']
    if require_available and not profile['available']:
        raise ValueError('Pinned official ChangeOS-r18 task file missing or incomplete; see algorithms/changeos/README.md')
    return profile


def object_vote(localization, pixel_damage):
    """Author-equivalent 8-connected weighted voting on a single valid-domain image.

    Damage logits class 0 does not vote. A component with no 1..4 votes resolves
    to class 1, as does an equal-score tie involving class 1 in the author code.
    """
    localization=np.asarray(localization,dtype=bool)
    pixel_damage=np.asarray(pixel_damage)
    if localization.ndim!=2 or pixel_damage.shape!=localization.shape or not np.isin(pixel_damage,[0,1,2,3,4]).all():
        raise ValueError('Object voting requires HxW localization and damage labels 0..4')
    components,count=label(localization,connectivity=2,background=0,return_num=True)
    if count==0:
        return np.zeros(localization.shape,dtype=np.uint8)
    # Summing via bincount avoids the author's per-object full-raster scan, while
    # preserving component definition, weights, ignored class0 and argmax tie order.
    scores=np.stack([np.bincount(components.ravel(),weights=(pixel_damage==cls).ravel(),minlength=count+1)*weight
                     for cls,weight in zip((1,2,3,4),(8.,38.,25.,11.))],axis=1)
    chosen=np.argmax(scores,axis=1).astype(np.uint8)+1
    chosen[0]=0
    return chosen[components]


class ChangeOSBackend:
    def __init__(self,profile,requested_device):
        import torch
        if requested_device not in ('auto','cpu','cuda','cuda:0'):
            raise ValueError('RS_DEVICE must be auto, cpu, cuda or cuda:0')
        if requested_device.startswith('cuda') and not torch.cuda.is_available():
            raise ValueError('CUDA was explicitly requested but is unavailable')
        self.device='cuda:0' if requested_device!='cpu' and torch.cuda.is_available() else 'cpu'
        self.profile=profile
        if sha256(profile['path'])!=profile['sha256']:
            raise ValueError('ChangeOS task-file SHA256 mismatch')
        self.model=torch.jit.load(profile['path'],map_location='cpu').eval().to(self.device)
        self.parameters=sum(p.numel() for p in self.model.parameters())
        if self.device=='cpu':
            torch.set_num_threads(1)

    def predict(self,before,after):
        import torch
        if before.shape!=(3,1024,1024) or after.shape!=before.shape:
            raise ValueError('ChangeOS expects two 3x1024x1024 RGB crops')
        image=torch.from_numpy(np.concatenate([before,after],axis=0).copy()).float()
        mean=torch.tensor([123.675,116.28,103.53]*2,dtype=torch.float32)[:,None,None]
        std=torch.tensor([58.395,57.12,57.375]*2,dtype=torch.float32)[:,None,None]
        image=((image-mean)/std).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            loc,dam=self.model(image)
            if tuple(loc.shape)!=(1,1,1024,1024) or tuple(dam.shape)!=(1,5,1024,1024):
                raise RuntimeError('Unexpected official ChangeOS localization/damage tensor shapes')
            if not torch.isfinite(loc).all() or not torch.isfinite(dam).all():
                raise RuntimeError('Non-finite ChangeOS logits')
            return {'building':(loc[0,0]>0).cpu().numpy(),
                    'pixel_damage':dam.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)}

    def provenance(self):
        return {'algorithm':'ChangeOS-r18','device':self.device,'parameters':self.parameters,
                'checkpoint_path':self.profile['path'],'checkpoint_sha256':self.profile['sha256'],
                'checkpoint_format':'official_torchscript','release':self.profile['release'],
                'source_commit':self.profile['source_commit'],'online_download':False,
                'normalization':'RGB uint8 0..255; subtract [123.675,116.28,103.53] twice, divide [58.395,57.12,57.375] twice'}


def get_backend():
    profile=checkpoint_profile(require_available=True)
    device=os.environ.get('RS_DEVICE','auto')
    key=(profile['path'],profile['sha256'],device)
    if key not in _cache:
        _cache[key]=ChangeOSBackend(profile,device)
    return _cache[key]
