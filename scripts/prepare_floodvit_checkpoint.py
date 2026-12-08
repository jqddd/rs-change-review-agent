"""Convert the hash-pinned official complete FloodViT model to tensor-only state.

Run in mcp_services/multidomain's environment. Only a closed list of known
torch/einops and vendored author classes can be unpickled, after SHA256 checking.
No arbitrary checkpoint path or executable configuration is accepted.
"""
import collections
import json
from pathlib import Path
import pickle
import sys
import types
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def main():
    import einops.layers.torch
    import torch
    from algorithms.multidomain_common import sha256
    from algorithms.floodvit.vendor import vision_transformer,finetuner
    meta_path=ROOT/'algorithms/floodvit/checkpoint.json';meta=json.loads(meta_path.read_text())
    source=ROOT/'RS-Weight/floodvit/floodvit.pt'
    if sha256(source)!=meta['original_checkpoint_sha256']:raise ValueError('Original official FloodViT file hash mismatch')
    class Restricted(pickle.Unpickler):
        def find_class(self,module,name):
            if module=='models.model_utilities' and name in ('Decoder','FinetunerSegmentation'):return getattr(finetuner,name)
            if module=='models.vision_transformer' and name in ('Attention','FeedForward','Transformer','ViT'):return getattr(vision_transformer,name)
            if module=='einops.layers.torch' and name=='Rearrange':return einops.layers.torch.Rearrange
            if module=='collections' and name=='OrderedDict':return collections.OrderedDict
            if module in ('builtins','__builtin__') and name=='set':return set
            if module=='torch' and name=='FloatStorage':return torch.FloatStorage
            if module=='torch._utils' and name in ('_rebuild_parameter','_rebuild_tensor_v2'):return getattr(torch._utils,name)
            if module.startswith('torch.nn.modules.') and name in ('GELU','ReLU','Softmax','ModuleList','Sequential','ConvTranspose2d','Dropout','Identity','Linear','LayerNorm','Upsample'):return getattr(torch.nn,name)
            raise pickle.UnpicklingError(f'Unsupported global {module}.{name}')
    pm=types.ModuleType('restricted_pickle');pm.Unpickler=Restricted;pm.load=lambda f,**kw:Restricted(f,**kw).load()
    torch.set_num_threads(4);original=torch.load(source,map_location='cpu',pickle_module=pm).eval()
    expected={'clamp_input':.15,'data_mean':[.0953,.0264],'data_std':[.0427,.0215],'num_channels':6,'num_classes':3,'scale_input':'normalize'}
    if any(original.configs.get(k)!=v for k,v in expected.items()):raise ValueError('Embedded inference configuration changed')
    state=original.state_dict();target=source.with_name('floodvit_state_dict.pt');torch.save(state,target)
    if len(state)!=meta['tensor_count'] or sha256(target)!=meta['tensor_checkpoint_sha256']:raise ValueError('Tensor-only export differs from pinned profile')
    from algorithms.floodvit.inference import build_model
    converted=build_model().eval();converted.load_state_dict(state,strict=True)
    generator=torch.Generator().manual_seed(20261205);sample=torch.randn(1,6,224,224,generator=generator)
    with torch.inference_mode():a=original(sample);b=converted(sample)
    error=float((a-b).abs().max())
    if error!=0:raise RuntimeError(f'Official-object vs reconstructed-graph logits differ: {error}')
    report={'original_sha256':sha256(source),'tensor_sha256':sha256(target),'strict_tensors':len(state),'reference_logits_maximum_absolute_error':error,'fixture':'seeded synthetic numerical parity; not scene accuracy'}
    out=ROOT/'reports/multidomain-integration-20261205';out.mkdir(parents=True,exist_ok=True)
    (out/'floodvit-parity.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))

if __name__=='__main__':main()
