"""WHU checkpoint key migration on the existing TinyCD inference graph.

The public WHU file has an extra `_mixing` namespace in exactly three final
mixing-layer tensor names compared with the published/current network. Rename
those keys bijectively; no tensor is discarded, initialized or shape-coerced.
This is an explicit compatibility adaptation, not evidence of source-training
architecture provenance or target-domain accuracy. See checkpoint.json.
"""
from pathlib import Path
import sys

import torch
from torchvision import transforms

SOURCE=Path(__file__).resolve().parents[1]/'tinycd'
sys.path.insert(0,str(SOURCE))
from inference import TinyCD, ChangeClassifier, MEAN, STD

PREFIX='_mixing_mask.2._mixing._convmix.'
RENAMES={PREFIX+key:'_mixing_mask.2._convmix.'+key for key in ('0.weight','0.bias','1.weight')}


def migrate_state(state):
    if not isinstance(state,dict) or not all(isinstance(v,torch.Tensor) for v in state.values()):
        raise ValueError('WHU weight must be a tensor mapping')
    if not set(RENAMES).issubset(state) or any(k in state for k in RENAMES.values()):
        raise ValueError('Unexpected WHU final mixing namespace; refusing ambiguous migration')
    mapped={RENAMES.get(k,k):v for k,v in state.items()}
    if len(mapped)!=len(state): raise ValueError('Non-bijective checkpoint migration')
    return mapped


class TinyCDWHU(TinyCD):
    def __init__(self,weight_path,device='cpu'):
        self.device=torch.device(device)
        self.model=ChangeClassifier(pretrained=False)
        state=torch.load(weight_path,map_location='cpu',weights_only=True)
        mapped=migrate_state(state)
        self.model.load_state_dict(mapped,strict=True)
        self.model.to(self.device).eval()
        self._normalize=transforms.Normalize(mean=MEAN,std=STD)
        self.load_report={'strict':True,'tensor_count':len(state),'renamed_keys':RENAMES,
            'ignored_tensors':0,'missing_tensors':0,'checkpoint_namespace_adaptation':True,
            'original_training_graph_not_independently_recovered':True}
