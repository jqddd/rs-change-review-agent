"""Hash-pinned offline AnyChange/SAM backend with explicit device and cache reset."""
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import sys
import threading
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
DIRECTORY=Path(__file__).resolve().parent
VENDOR=DIRECTORY/'vendor'
_cache={}


def sha256(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def checkpoint_profile():
    p=json.loads((DIRECTORY/'checkpoint.json').read_text(encoding='utf-8'))
    path=Path(os.environ.get('RS_WEIGHT_PATH',str(ROOT/'RS-Weight/anychange'/p['filename'])))
    if not path.is_absolute():raise ValueError('RS_WEIGHT_PATH must be an absolute local path')
    p.update(path=str(path.resolve()),available=path.is_file())
    return p


class AnyChangeBackend:
    def __init__(self,profile,requested_device):
        import torch
        if requested_device not in {'auto','cpu','cuda','cuda:0'}:raise ValueError('RS_DEVICE must be auto/cpu/cuda/cuda:0')
        if requested_device.startswith('cuda') and not torch.cuda.is_available():raise ValueError('CUDA requested but unavailable; explicitly choose CPU')
        self.device='cuda:0' if requested_device!='cpu' and torch.cuda.is_available() else 'cpu'
        self.profile=profile
        if not profile['available'] or sha256(profile['path'])!=profile['sha256']:
            raise ValueError('Pinned official SAM ViT-B file missing or SHA256 mismatched; no random-weight fallback')
        upstream=json.loads((DIRECTORY/'UPSTREAM.json').read_text(encoding='utf-8'))
        for item in upstream['files']:
            # UPSTREAM.json records Windows paths, including on POSIX checkouts.
            relative = PureWindowsPath(item['local'])
            if relative.anchor or '..' in relative.parts:
                raise ValueError('Invalid AnyChange source reference')
            path = DIRECTORY.joinpath(*relative.parts).resolve(strict=True)
            if not path.is_relative_to(DIRECTORY) or sha256(path) != item['local_sha256']:
                raise ValueError('Pinned AnyChange inference source hash mismatch')
        sys.path.insert(0,str(VENDOR))
        from torchange.models.segment_any_change.anychange import AnyChange
        if self.device=='cpu' and threading.current_thread() is threading.main_thread():
            torch.set_num_threads(1)
        self.model=AnyChange('vit_b',sam_checkpoint=profile['path'],device=self.device)
        self.model.sam.eval()
        self.parameters=sum(p.numel() for p in self.model.sam.parameters())
        self.upstream=upstream

    def predict(self,before,after,policy,point=None):
        import torch
        from torchange.models.segment_any_change.segment_anything.utils.amg import rle_to_mask
        self.model.clear_cached_embedding()
        self.model.make_mask_generator(points_per_side=policy['points_per_side'],points_per_batch=policy['points_per_batch'],
            pred_iou_thresh=policy['pred_iou_thresh'],stability_score_thresh=policy['stability_score_thresh'],
            box_nms_thresh=policy['box_nms_thresh'],min_mask_region_area=0)
        self.model.set_hyperparameters(change_confidence_threshold=policy['change_confidence_threshold_degrees'],
            auto_threshold=False,use_normalized_feature=True,area_thresh=policy['area_thresh'],
            match_hist=False,object_sim_thresh=policy['object_similarity_threshold_degrees'],bitemporal_match=True)
        try:
            with torch.inference_mode():
                if point is None:
                    prediction=self.model(before,after)
                    rles=prediction['masks'];scores=prediction['scores'];boxes=prediction['boxes']
                else:
                    # The author point matcher indexes the first query proposal. An absent
                    # proposal is an actionable error, not evidence of no temporal change.
                    temporal=1 if point['temporal']=='before' else 2
                    query_image=before if temporal==1 else after
                    qmask=self.model.single_point_q_mask([point['x'],point['y']],query_image)
                    if not bool(qmask.any()):raise ValueError('SAM produced no usable point-query mask; choose another visible point or review the frozen proposal policy')
                    cmasks=self.model.single_point_match([point['x'],point['y']],temporal,before,after)
                    rles=cmasks['rles'];scores=cmasks['change_confidence'];boxes=cmasks['boxes']
                masks=np.stack([rle_to_mask(rle) for rle in rles]).astype(bool) if len(rles) else np.empty((0,*before.shape[:2]),bool)
                scores=scores.detach().cpu().numpy().astype(np.float32) if isinstance(scores,torch.Tensor) else np.asarray(scores,np.float32)
                boxes=boxes.detach().cpu().numpy().astype(np.float32) if isinstance(boxes,torch.Tensor) else np.asarray(boxes,np.float32)
            if not np.isfinite(scores).all() or not np.isfinite(boxes).all():raise RuntimeError('Nonfinite upstream candidate score/box')
            return {'masks':masks,'scores':scores,'boxes':boxes,'mode':'automatic' if point is None else 'single_point'}
        finally:
            self.model.clear_cached_embedding()

    def provenance(self):
        return {'algorithm':'official AnyChange v1','model_type':'SAM ViT-B','device':self.device,'parameters':self.parameters,
            'checkpoint_sha256':self.profile['sha256'],'checkpoint_path':self.profile['path'],
            'runtime_weights_only':True,'state_dict_strict':True,'random_weight_fallback':False,
            'upstream_repo':self.upstream['repo'],'upstream_commit':self.upstream['commit'],
            'source_adaptations':self.upstream['adaptations'],'fine_tuning_performed':False}


def get_backend():
    profile=checkpoint_profile();device=os.environ.get('RS_DEVICE','auto');key=(profile['path'],profile['sha256'],device)
    if key not in _cache:_cache[key]=AnyChangeBackend(profile,device)
    return _cache[key]
