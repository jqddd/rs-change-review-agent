"""Compare the inference port to pinned author classes with real MMCV/MMSeg.

Run in the existing change-agent conda Python with project-local reference
dependencies mmcv1.5.0/mmseg0.24.1, matching the author's framework versions.
This checks eval arithmetic against author class bodies, not original training
or benchmark accuracy. Only class definitions from pinned source are executed;
the checkpoint config is never executed. No framework shims or dummy layers.
"""
import ast
import json
from pathlib import Path
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'work/building-domain-integration/reference-deps'))


def main():
    import torch
    import torch.nn as nn
    from torch.nn import functional as F
    import mmcv
    import mmseg
    from mmcv.cnn import ConvModule, Conv2d, build_activation_layer, build_norm_layer, build_conv_layer
    from mmcv.cnn.bricks.drop import build_dropout
    from mmcv.runner import BaseModule, Sequential, auto_fp16, force_fp32
    from abc import ABCMeta, abstractmethod
    from mmseg.ops import resize
    from algorithms.changer_s2looking.model import ChangerS2Looking
    torch.set_num_threads(4)
    scope = dict(torch=torch, nn=nn, F=F, ConvModule=ConvModule, Conv2d=Conv2d,
        build_activation_layer=build_activation_layer, build_norm_layer=build_norm_layer,
        build_dropout=build_dropout, BaseModule=BaseModule, Sequential=Sequential,
        resize=resize, auto_fp16=auto_fp16, force_fp32=force_fp32,
        build_conv_layer=build_conv_layer, _BatchNorm=nn.modules.batchnorm._BatchNorm,
        ABCMeta=ABCMeta, abstractmethod=abstractmethod, warnings=warnings,
        build_loss=lambda cfg: nn.CrossEntropyLoss())
    # Avoid mmseg.models.__init__ importing unrelated CUDA focal-loss operators.
    # Use its unchanged class bodies and real MMCV layers; the training-only
    # default loss factory uses torch CE and is never evaluated in this check.
    dependency_root = ROOT/'work/building-domain-integration/reference-deps/mmseg/models'
    for rel in ['utils/res_layer.py', 'backbones/resnet.py', 'decode_heads/decode_head.py']:
        path=dependency_root/rel
        tree=ast.parse(path.read_text(encoding='utf-8'))
        classes=[x for x in tree.body if isinstance(x,ast.ClassDef)]
        for node in classes: node.decorator_list=[]
        exec(compile(ast.fix_missing_locations(ast.Module(body=classes,type_ignores=[])),str(path),'exec'),scope)
    base = ROOT / 'algorithms/changer_s2looking/reference/legacy'
    for file in ['feature_fusion.py', 'opencd/models/backbones/interaction_resnet.py', 'opencd/models/decode_heads/changer.py']:
        path = base / file
        tree = ast.parse(path.read_text(encoding='utf-8'))
        classes = [x for x in tree.body if isinstance(x, ast.ClassDef)]
        for node in classes:
            node.decorator_list = []  # registry only; retain all method bodies
        module = ast.fix_missing_locations(ast.Module(body=classes, type_ignores=[]))
        exec(compile(module, str(path), 'exec'), scope)
    ref = nn.Module()
    ref.backbone = scope['IA_ResNetV1c'](depth=18, norm_cfg=dict(type='SyncBN', requires_grad=True),
        strides=(1,2,2,2), dilations=(1,1,1,1), contract_dilation=True)
    ref.decode_head = scope['Changer'](in_channels=[64,128,256,512], in_index=[0,1,2,3], channels=128,
        num_classes=2, dropout_ratio=.1, norm_cfg=dict(type='SyncBN',requires_grad=True), align_corners=False)
    port = ChangerS2Looking()
    state = torch.load(ROOT/'RS-Weight/changer_s2looking/changer_r18_s2looking_state_dict.pt', map_location='cpu', weights_only=True)
    ref.load_state_dict(state, strict=True);port.load_state_dict(state, strict=True)
    ref.eval();port.eval()
    results = []
    for size in [64,128]:
        torch.manual_seed(137+size)
        a,b = torch.randn(1,3,size,size),torch.randn(1,3,size,size)
        with torch.inference_mode():
            raw = ref.decode_head(ref.backbone(a,b))
            expected = F.interpolate(raw, size=(size,size), mode='bilinear', align_corners=False)
            actual = port(a,b)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        results.append({'size':size,'logit_max_absolute_error':float((actual-expected).abs().max()),
                        'argmax_equal':bool(torch.equal(actual.argmax(1),expected.argmax(1)))})
    report = {'status':'passed','source_class_bodies':'Open-CD 6c1ee51605311338f860eec7bc8a06b9f4f39abb, registry decorators removed only',
        'reference_dependencies':{'mmcv':mmcv.__version__,'mmseg':mmseg.__version__,'torch':torch.__version__},
        'strict_tensor_count':len(state), 'cases':results,
        'scope':'Random normalized tensor numerical compatibility, not scene precision or full original software environment'}
    out = ROOT/'reports/building-domain-integration-20261205'
    out.mkdir(parents=True,exist_ok=True)
    (out/'changer-reference.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
