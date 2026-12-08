"""Official BiFA forward, with fixed SYSU/DSIFN/CLCD task weights.

The official demo ignores legacy checkpoint extras. We require a pinned exact
extra-key list, and require every current tensor and shape, before strict loading.
"""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image
import torch

HERE=Path(__file__).resolve().parent
PROFILES={'sysu':('SYSU-CD',256),'dsifn':('DSIFN-CD',512),'clcd':('CLCD',512)}

class BiFADetector:
    def __init__(self,weight_path,device='auto',profile='sysu'):
        if profile not in PROFILES:raise ValueError('Unknown fixed BiFA profile')
        torch.set_num_threads(int(os.environ.get('RS_NUM_THREADS','4')))
        self.profile=profile;self.dataset,self.size=PROFILES[profile]
        self.device=torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu') if device=='auto' else device)
        self.weight_path=Path(weight_path);meta=json.loads((HERE/'checkpoints.json').read_text())[profile]
        with self.weight_path.open('rb') as f:self.digest=hashlib.file_digest(f,'sha256').hexdigest()
        if self.digest!=meta['sha256']:raise ValueError('BiFA task checkpoint hash differs from the pinned official file')
        from .vendor.bifa import BiFA
        self.model=BiFA(backbone='mit_b0');state=torch.load(self.weight_path,map_location='cpu',weights_only=True);current=self.model.state_dict()
        missing=sorted(set(current)-set(state));extra=sorted(set(state)-set(current));wrong=[k for k in current if k in state and current[k].shape!=state[k].shape]
        if missing or wrong or extra!=meta['official_demo_unused_keys']:raise ValueError(f'BiFA checkpoint audit failed: missing={missing}, shapes={wrong}; unexpected legacy keys differ')
        self.model.load_state_dict({k:state[k] for k in current},strict=True);self.model.to(self.device).eval()
        self.loading={'current_tensors':len(current),'loaded_current_tensors':len(current),'missing_keys':[],'shape_mismatches':[],'legacy_unused_tensor_count':len(extra),'legacy_unused_keys':extra,
                      'policy':'official demo strict=False reproduced with an exact extra-key allowlist; all current tensors loaded strictly'}
    @torch.inference_mode()
    def detect(self,image_before,image_after):
        def prepare(path):
            from mcp_services.common import validate_image
            validate_image(str(path),'image',input_size=(self.size,self.size))
            with Image.open(path) as image:a=np.asarray(image,np.float32)/255*2-1
            return torch.from_numpy(a.transpose(2,0,1).copy())[None].to(self.device)
        logits=self.model(prepare(image_before),prepare(image_after))
        if tuple(logits.shape)!=(1,2,self.size,self.size) or not torch.isfinite(logits).all():raise RuntimeError('Invalid BiFA logits')
        return logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
    def provenance(self):
        return {'model':'BiFA mit_b0','training_dataset':self.dataset,'source_commit':'4b439a449f27d51555273d4d5b8ac36b5befa40d','checkpoint_sha256':self.digest,'checkpoint_loading':self.loading,
                'preprocessing':'native RGB/255*2-1; no resize','portable_changes':['removed ImageNet initialization; full task weights loaded','CUDA-only coordinate tensors now follow input device','unused SegFormer head reproduced in torch for strict current-state coverage'],
                'independent_domain_accuracy_validated':False,'official_full_graph_equivalence_validated':False}
