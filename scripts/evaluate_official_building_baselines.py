"""Source-protocol checks, original-domain tests and same-instance external tests.

Official test partitions are not automatically independent of upstream checkpoint
selection. Published-script compatibility and those limitations are recorded.
"""
import argparse
import ast
from collections.abc import Sized
from importlib import import_module, util
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from typing import List, Tuple

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image
from evaluation.core import aggregate, counts, digest_json, read_json, semantic_metrics, sha256_file, write_json
CODE_SHA256=sha256_file(Path(__file__))

ORDER=('tinycd','tinycd_whu','bit','changeformer','mci','snunet_whole','snunet_tile','ddpm_cd')


def implementation_files(profile):
    base=profile['base_model']
    directories=[ROOT/'algorithms'/('snunet' if base=='snunet' else base)]
    if base=='mci':directories=[ROOT/'Multi_change/model']
    if base=='tinycd_whu':directories.append(ROOT/'algorithms/tinycd')
    files={p for directory in directories for p in directory.rglob('*.py') if '__pycache__' not in p.parts}
    files.update([Path(__file__),ROOT/f"mcp_services/{profile['service']}/server.py",ROOT/'mcp_services/common.py',ROOT/'mcp_services/legacy_backend.py'])
    if base in ('tinycd','tinycd_whu'):files.add(ROOT/'mcp_services/tinycd/backend.py')
    if base=='mci':files.update([ROOT/'mcp_services/mci_road/backend.py',ROOT/'Multi_change/data/LEVIR_MCI.py'])
    return {str(p.relative_to(ROOT)):sha256_file(p) for p in sorted(files)}


def load_module(path,name):
    spec=util.spec_from_file_location(name,path)
    module=util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def classes_only(path,scope):
    tree=ast.parse(path.read_text(encoding='utf-8'))
    nodes=[n for n in tree.body if isinstance(n,ast.ClassDef)]
    for node in nodes:node.decorator_list=[]
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),scope)
    return scope


def prepare(out):
    previous=read_json(ROOT/'reports/building-external-20261208/frozen-v1/study.json')
    levir=read_json(ROOT/'RS-Dataset/LEVIR-CD/official-test-256-manifest.json')
    whole=read_json(ROOT/'RS-Dataset/LEVIR-CD/official-test-manifest.json')
    whu=read_json(ROOT/'RS-Dataset/WHU-CD/annotated-test-744/manifest.json')
    mci=read_json(ROOT/'work/model-suitability-eval-20261122/prepared/manifest.json')
    mci_samples=[]
    for row in mci['images']:
        files={phase:str(Path(mci['data_root'])/'test'/folder/row['name']) for phase,folder in [('before','A'),('after','B'),('label','label')]}
        mci_samples.append({'dataset_id':'levir-mci','id':row['name'],'role':'evaluation','foreground':255,
            'files':files,'sha256':{phase:row['sha256'][folder] for phase,folder in [('before','A'),('after','B'),('label','label')]}})
    whu_samples=[{'dataset_id':'whu','id':r['source_id'],'role':'evaluation','foreground':1,
                 'files':r['files'],'sha256':r['sha256']} for r in whu['pairs']]
    if len(mci_samples)!=1929 or len(whu_samples)!=744 or len(levir['samples'])!=2048 or len(whole['samples'])!=128:
        raise ValueError('Unexpected source partition counts')
    profiles={}
    for name in ORDER:
        original='snunet' if name.startswith('snunet_') else name
        spec=previous['models'][original]
        profiles[name]={**spec,'base_model':original,'runtime_service':'anychange' if name.startswith('snunet_') else spec['runtime_service'],
            'native_samples':whole['samples'] if name=='snunet_whole' else mci_samples if name=='mci' else whu_samples if name=='tinycd_whu' else levir['samples'],
            'protocol':'Open-CD whole-image resize to 1024, bilinear logit restore' if name=='snunet_whole' else 'deployed native RGB256 evaluation',
            'independence_limit': 'official test was also upstream validation/checkpoint-selection input; not strict unseen test' if original in ('bit','changeformer','snunet') else
                'WHU mirror split; exact TinyCD-author preprocessed split and original WHU graph not independently recovered' if original=='tinycd_whu' else
                'official test partition; exact upstream checkpoint-selection history unavailable'}
    sources=[ROOT/p for p in ['RS-Dataset/LEVIR-CD/official-test-256-manifest.json','RS-Dataset/LEVIR-CD/official-test-manifest.json',
        'RS-Dataset/WHU-CD/annotated-test-744/manifest.json','work/model-suitability-eval-20261122/prepared/manifest.json',
        'reports/building-external-20261208/frozen-v1/study.json']]
    study={'schema_version':'1.0','profiles':profiles,'order':list(ORDER),
        'external_samples':[r for r in previous['samples'] if r['role']=='evaluation'],
        'source_manifests':{str(p.relative_to(ROOT)):sha256_file(p) for p in sources},
        'scope':'Full original benchmark partitions where available; WHU is a checked public mirror split, not authenticated TinyCD-author partition. Same loaded instance for native then external. No image-quality gate or Agent selection. C16 1024 and 256 protocols kept separate.',
        'rng':'DDPM current deployment preserves NumPy/Torch state and resets seed 0 per pair. This differs from an unspecified continuous upstream test RNG stream; no bit-identical paper-score claim.',
        'label_rules':{'tinycd':'LEVIR raw>0 (author matplotlib PNG float -> clip(mask*255,0,1))',
                       'bit_changeformer_ddpm':'LEVIR raw//255 or equivalent float-label integer cast',
                       'snunet':'Open-CD raw>=128', 'mci':'LEVIR-MCI 0/128/255 -> 0/1/2; class2 is building'},
        'external_whole_note':'C16 uses the original resize rule on each frozen 256 external crop, then restores logits to its original 256 grid. This is an evaluation protocol, not an expanded MCP input contract.'}
    write_json(out/'study.json',study)
    return study


def truth_for(sample,model):
    with Image.open(sample['files']['label']) as image:label=np.asarray(image)
    if label.ndim==3:
        if not np.array_equal(label[:,:,0],label[:,:,1]) or not np.array_equal(label[:,:,0],label[:,:,2]):
            raise ValueError('Ambiguous multichannel annotation')
        label=label[:,:,0]
    valid=label!=255 if sample['dataset_id']=='valaiscd' else np.ones(label.shape,bool)
    if sample['dataset_id']=='levir':
        gt=label>0 if model=='tinycd' else label>=128 if model=='snunet' else label==255
    else:gt=label==sample['foreground']
    return label,gt,valid


def reference_inputs(model,backend,before,after):
    """Exercise original test transform method bodies on real image pixels."""
    import torch
    from torchvision import transforms
    if model in ('tinycd','tinycd_whu'):
        from torch.utils.data import Dataset
        path=ROOT/'algorithms/tinycd/dataset/dataset.py'
        scope=classes_only(path,{'Dataset':Dataset,'Sized':Sized,'List':List,'Tuple':Tuple,'Tensor':torch.Tensor,'torch':torch,'np':np})
        dataset=scope['MyDataset'].__new__(scope['MyDataset'])
        dataset._normalize=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
        arrays=[]
        for p in (before,after):
            with Image.open(p) as image:arrays.append(np.asarray(image,dtype=np.float32)/np.float32(255))
        # imread PNG decoding is represented by lossless PIL RGB/255; the
        # author's actual _to_tensors method body is retained.
        a,b,_=dataset._to_tensors(arrays[0],arrays[1],np.zeros(arrays[0].shape[:2],np.int64))
        return a.unsqueeze(0),b.unsqueeze(0),[path]
    if model in ('bit','changeformer'):
        path=ROOT/f'algorithms/{model}/datasets/data_utils.py'
        module=load_module(path,'official_test_transforms_'+model)
        images=[]
        for p in (before,after):
            with Image.open(p) as image:images.append(np.asarray(image.convert('RGB')))
        tensors,_=module.CDDataAugmentation(img_size=256).transform(images,[],to_tensor=True)
        return tensors[0].unsqueeze(0),tensors[1].unsqueeze(0),[path]
    if model=='ddpm_cd':
        path=ROOT/'reports/official-baselines-20261208/sources/ddpm-data_util.py'
        module=load_module(path,'official_ddpm_test_transforms')
        values=[]
        for p in (before,after):
            with Image.open(p) as image:values.append(module.transform_augment_cd(image.convert('RGB'),split='test',min_max=(-1,1)).unsqueeze(0))
        return *values,[path]
    if model=='mci':
        import imageio.v2 as imageio
        from torch.utils.data import Dataset
        path=ROOT/'Multi_change/data/LEVIR_MCI.py'
        scope=classes_only(path,{'Dataset':Dataset,'torch':torch,'np':np})
        dataset=scope['LEVIRCCDataset'].__new__(scope['LEVIRCCDataset'])
        dataset.mean=[.39073*255,.38623*255,.32989*255];dataset.std=[.15329*255,.14628*255,.13648*255]
        a,b=imageio.imread(before),imageio.imread(after)
        dataset.files=[{'imgA':a,'imgB':b,'seg_label':np.zeros(a.shape,np.uint8),'token':None,'token_id':None,'name':'parity'}]
        a,b,*_=dataset.__getitem__(0)
        return torch.from_numpy(a).unsqueeze(0),torch.from_numpy(b).unsqueeze(0),[path]
    raise ValueError(model)


def c16_inputs(before,after,resize_to=1024):
    import cv2
    import torch
    tensors=[];shape=None
    for path in (before,after):
        image=cv2.imread(str(path),cv2.IMREAD_COLOR)
        if image is None:raise ValueError('Cannot decode C16 source image')
        if shape is not None and shape!=image.shape[:2]:raise ValueError('Input shapes differ')
        shape=image.shape[:2]
        if resize_to is not None:image=cv2.resize(image,(resize_to,resize_to),interpolation=cv2.INTER_LINEAR)
        image=image.astype(np.float32)
        cv2.cvtColor(image,cv2.COLOR_BGR2RGB,dst=image)
        cv2.subtract(image,np.array([123.675,116.28,103.53],dtype=np.float64).reshape(1,-1),dst=image)
        cv2.multiply(image,(1/np.array([58.395,57.12,57.375],dtype=np.float64)).reshape(1,-1),dst=image)
        tensors.append(torch.from_numpy(image.transpose(2,0,1).copy()).unsqueeze(0))
    return tensors[0],tensors[1],shape


def parity(profile,backend,samples,out):
    import torch
    import torch.nn.functional as F
    # Compare arithmetic with deterministic full-precision CUDA kernels, then
    # restore deployment flags before measuring native/external inference.
    previous_precision=(torch.backends.cudnn.allow_tf32,torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.deterministic)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    model=profile['base_model'];details=[]
    detector=backend.model if model.startswith('tinycd') else getattr(backend,'detector',None)
    reference_backbone=None
    if model=='snunet':
        source=ROOT/'reports/official-baselines-20261208/sources/opencd_snunet.py'
        expected=read_json(ROOT/'algorithms/snunet/opencd_source.json')['upstream']['backbone']['sha256']
        if sha256_file(source)!=expected:raise ValueError('Pinned C16 author backbone source changed')
        scope=classes_only(source,{'torch':torch,'nn':torch.nn})
        reference_backbone=scope['SNUNet_ECAM'](in_channels=3,base_channel=16).to(backend.device).eval()
        reference_backbone.load_state_dict(detector.model.backbone.state_dict(),strict=True)
    selected=sorted(samples,key=lambda r:digest_json(['official-parity-v1',r['dataset_id'],r['id']]))[:4]
    for sample in selected:
        for phase in ('before','after'):
            if sha256_file(sample['files'][phase])!=sample['sha256'][phase]:raise ValueError('Parity source image changed')
        before,after=map(Path,(sample['files']['before'],sample['files']['after']))
        with torch.inference_mode():
            if model=='snunet':
                if profile['variant']=='snunet_whole':
                    a,b,shape=c16_inputs(before,after);actual_a,actual_b=a,b
                else:
                    a,b,shape=c16_inputs(before,after,resize_to=None)
                    actual_a,actual_b=detector._preprocess(before,detector.profile),detector._preprocess(after,detector.profile)
                tensor_error=max(float((a-actual_a).abs().max()),float((b-actual_b).abs().max()))
                a,b=a.to(backend.device),b.to(backend.device)
                expected=F.conv2d(reference_backbone(a,b)[-1],detector.model.decode_head.conv_seg.weight,detector.model.decode_head.conv_seg.bias)
                expected=F.interpolate(expected,size=shape,mode='bilinear',align_corners=False)
                actual=F.interpolate(detector.model(actual_a.to(backend.device),actual_b.to(backend.device)),size=shape,mode='bilinear',align_corners=False)
                sources=[ROOT/'reports/official-baselines-20261208/sources/opencd_snunet.py',ROOT/'reports/official-baselines-20261208/sources/c16_embedded_config.txt']
            else:
                a,b,sources=reference_inputs(model,backend,before,after)
                if model=='mci':deployed_a,deployed_b=backend.preprocess(before).cpu(),backend.preprocess(after).cpu()
                elif model.startswith('tinycd'):deployed_a,deployed_b=detector._preprocess(str(before)),detector._preprocess(str(after))
                else:deployed_a,deployed_b=detector._preprocess(before),detector._preprocess(after)
                tensor_error=max(float((a-deployed_a).abs().max()),float((b-deployed_b).abs().max()))
                torch.testing.assert_close(a,deployed_a,rtol=1e-5,atol=1e-6)
                torch.testing.assert_close(b,deployed_b,rtol=1e-5,atol=1e-6)
                a,b=a.to(backend.device),b.to(backend.device)
                if model=='mci':
                    fa,fb=backend.model.encoder(a,b);_,_,expected=backend.model.encoder_trans(fa,fb)
                    actual=backend.predict_logits(before,after)
                elif model=='ddpm_cd':
                    from algorithms.ddpm_cd.inference import fixed_noise,PROFILE
                    with fixed_noise(0,detector.device):
                        feats_a=[];feats_b=[]
                        for t in PROFILE['timesteps']:
                            _,da=detector.diffusion.feats(a,t);_,db=detector.diffusion.feats(b,t)
                            feats_a.append(da);feats_b.append(db)
                        expected=detector.head(feats_a,feats_b)
                        del feats_a,feats_b,da,db
                    with fixed_noise(0,detector.device):actual=detector._predict_logits(detector._preprocess(before).to(backend.device),detector._preprocess(after).to(backend.device))
                else:
                    expected=detector.model(a,b)
                    actual=detector.model(deployed_a.to(backend.device),deployed_b.to(backend.device))
                    if model=='changeformer':expected,actual=expected[-1],actual[-1]
            torch.testing.assert_close(actual,expected,rtol=1e-4,atol=1e-4)
            if model.startswith('tinycd'):ep,ap=expected[:,0]>.5,actual[:,0]>.5
            else:ep,ap=expected.argmax(1),actual.argmax(1)
            details.append({'dataset_id':sample['dataset_id'],'id':sample['id'],'preprocess_max_abs_error':tensor_error,
                'source_image_sha256':{p:sample['sha256'][p] for p in ('before','after')},
                'logit_max_abs_error':float((expected-actual).abs().max()),'mask_disagreement_pixels':int((ep!=ap).sum()),
                'reference_sources':{str(p.relative_to(ROOT)):sha256_file(p) for p in sources}})
    write_json(out/'parity.json',{'passed':True,'study_sha256':profile['study_sha256'],
        'worker_code_sha256':CODE_SHA256,'precision':'TF32 disabled, deterministic cuDNN during numerical parity only',
        'implementation_files':implementation_files(profile),
        'scope':'Original test transform methods and output selection; shared original networks. C16 author backbone independently instantiated. DDPM full-feature vs retained-feature loop at identical per-pair seed. Not the complete original training/evaluation program.', 'checks':details})
    del reference_backbone
    torch.backends.cudnn.allow_tf32,torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.deterministic=previous_precision
    torch.cuda.empty_cache()


def infer(backend,profile,sample):
    import torch
    import torch.nn.functional as F
    before,after=map(Path,(sample['files']['before'],sample['files']['after']))
    if profile['variant']=='snunet_whole':
        a,b,shape=c16_inputs(before,after)
        with torch.inference_mode():
            logits=backend.detector.model(a.to(backend.device),b.to(backend.device))
            result=F.interpolate(logits,size=shape,mode='bilinear',align_corners=False).argmax(1)[0].cpu().numpy().astype(np.uint8)
        return result,None
    if profile['base_model']=='mci':
        semantic=backend.predict_logits(before,after).argmax(1)[0].cpu().numpy().astype(np.uint8)
        return (semantic==2).astype(np.uint8),semantic
    return np.asarray(backend.detect(before,after)),None


def worker(name,out,check_only=False):
    import torch
    study=read_json(out/'study.json');profile=dict(study['profiles'][name],variant=name,study_sha256=sha256_file(out/'study.json'))
    directory=out/name;directory.mkdir(exist_ok=True);masks=directory/'predictions';masks.mkdir(exist_ok=True)
    identity=sha256_file(out/'study.json')
    for item in profile['weights']:
        if sha256_file(ROOT/item['path'])!=item['sha256']:raise ValueError('Checkpoint identity changed')
    service=import_module(f"mcp_services.{profile['service']}.server").service
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    start=perf_counter();backend=service.backend_factory(service.weight_path,'cuda');torch.cuda.synchronize();load=perf_counter()-start
    def current(path):
        return path.exists() and read_json(path).get('study_sha256')==identity and read_json(path).get('worker_code_sha256')==CODE_SHA256 and read_json(path).get('implementation_files')==implementation_files(profile)
    if not current(directory/'parity.json'):
        parity(profile,backend,profile['native_samples'],directory)
    if not current(directory/'external-parity/parity.json'):
        parity(profile,backend,study['external_samples'],directory/'external-parity')
    if check_only:
        print(name,'preflight passed',flush=True);return
    all_samples=[('official_test',r) for r in profile['native_samples']]+[('external',r) for r in study['external_samples']]
    row_path=directory/'rows.json';rows=read_json(row_path) if row_path.exists() else []
    identity_path=directory/'identity.json'
    record={'study_sha256':identity,'weights':profile['weights'],'variant':name,'protocol':profile['protocol'],
            'torch':torch.__version__,'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(0),
            'worker_code_sha256':CODE_SHA256,
            'implementation_files':implementation_files(profile),
            'precision_flags':{'cudnn_tf32':torch.backends.cudnn.allow_tf32,'matmul_tf32':torch.backends.cuda.matmul.allow_tf32,
                               'cudnn_deterministic':torch.backends.cudnn.deterministic}}
    if identity_path.exists() and read_json(identity_path)!=record:raise ValueError('Resume identity changed')
    write_json(identity_path,record)
    for position,(phase,sample) in enumerate(all_samples):
        for key,path in sample['files'].items():
            if sha256_file(path)!=sample['sha256'][key]:raise ValueError('Frozen input or annotation changed')
        if position<len(rows):
            saved=rows[position]
            if (saved['phase'],saved['dataset_id'],saved['id'])!=(phase,sample['dataset_id'],sample['id']) or sha256_file(saved['mask'])!=saved['mask_sha256']:
                raise ValueError('Saved prediction changed')
            continue
        start=perf_counter();prediction,semantic=infer(backend,profile,sample);torch.cuda.synchronize();seconds=perf_counter()-start
        label,truth,valid=truth_for(sample,profile['base_model'])
        if prediction.shape!=truth.shape or not np.isin(prediction,(0,1)).all():raise ValueError('Prediction encoding/grid differs')
        path=masks/f"{phase}-{sample['dataset_id']}-{sample['id']}.png";Image.fromarray(prediction.astype(np.uint8)).save(path)
        row={'phase':phase,'dataset_id':sample['dataset_id'],'id':sample['id'],**counts(prediction[valid],truth[valid]),
             'inference_seconds':seconds,'mask':str(path),'mask_sha256':sha256_file(path),
             'positive_label_pixels':int(truth[valid].sum()),'valid_pixels':int(valid.sum())}
        if semantic is not None and sample['dataset_id']=='levir-mci':
            gt=np.where(label==255,2,np.where(label==128,1,0))
            row['semantic_confusion']=np.bincount((3*gt+semantic).ravel(),minlength=9).reshape(3,3).tolist()
        rows.append(row)
        if len(rows)%32==0:
            write_json(row_path,rows);print(name,len(rows),'/',len(all_samples),flush=True)
    write_json(row_path,rows)
    summary={'identity':record,'load_seconds':load,'sample_counts':{},'scores':{},'independence_limit':profile['independence_limit']}
    for phase in ('official_test','external'):
        for domain in sorted({r['dataset_id'] for r in rows if r['phase']==phase}):
            group=[r for r in rows if r['phase']==phase and r['dataset_id']==domain]
            summary['sample_counts'][phase+'/'+domain]=len(group);summary['scores'][phase+'/'+domain]=aggregate(group)
    confusion=[r['semantic_confusion'] for r in rows if 'semantic_confusion' in r]
    if confusion:summary['mci_three_class_scores']=semantic_metrics(np.sum(confusion,axis=0),[0,1,2])
    write_json(directory/'summary.json',summary);print(name,'finished',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'reports/official-baselines-20261208/full-v1')
    parser.add_argument('--worker',choices=ORDER)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if args.worker:worker(args.worker,out,args.check_only);return
    study=read_json(out/'study.json') if (out/'study.json').exists() else prepare(out)
    for name in study['order']:
        if not args.check_only and (out/name/'summary.json').exists():continue
        runtime=study['profiles'][name]['runtime_service']
        log=out/(name+('-preflight' if args.check_only else '-full')+'.log')
        with log.open('wb') as stream:
            result=subprocess.run([str(ROOT/f'mcp_services/{runtime}/.venv/Scripts/python.exe'),str(Path(__file__).resolve()),
                            '--worker',name,'--output',str(out)]+(['--check-only'] if args.check_only else []),cwd=ROOT,
                           stdout=stream,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode:
            print(log.read_text(encoding='utf-8',errors='replace')[-7000:],flush=True)
            raise RuntimeError(f'{name} failed; log: {log}')
        print(name,'preflight complete' if args.check_only else 'full evaluation complete',flush=True)
    if args.check_only:
        print('All preflights passed',flush=True);return
    write_json(out/'summary.json',{'study_sha256':sha256_file(out/'study.json'),
        'scope':study['scope'],'profiles':{name:read_json(out/name/'summary.json') for name in study['order']},
        'limitations':['Official benchmark partition does not prove unseen checkpoint-selection data.',
            'WHU original author split and graph unavailable; mirror result is compatibility evidence.',
            'DDPM per-image fixed seed differs from an unspecified continuous original RNG stream.',
            'Original script pre/postprocessing and network paths checked; no complete legacy framework/program recreation claim.']})
    print(out/'summary.json',flush=True)

if __name__=='__main__':main()
