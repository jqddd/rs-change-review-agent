"""Official BRIGHT optical-before/SAR-after task checkpoint and source graph."""
import json,os,time
from pathlib import Path
import numpy as np
import torch
from algorithms.multidomain_common import *

ROOT=Path(__file__).resolve().parents[2]
MEAN=np.array([123.675,116.28,103.53],np.float32)[:,None,None]
STD=np.array([58.395,57.12,57.375],np.float32)[:,None,None]

def prepare_inputs(value):
    p,m=manifest(value,'changemamba_bright');dated_pair(m);files={p};grid=None;images=[];joint=None
    if m.get('aligned') is not True or m.get('radiometric_profile')!='BRIGHT_published_uint8':raise ValueError('Require aligned=true and explicit BRIGHT_published_uint8 radiometric profile, not raw SAR power/dB')
    for phase,modality,count in [('before','optical',3),('after','SAR',1)]:
        obs=m[phase]
        if obs.get('modality')!=modality or obs.get('unit')!='BRIGHT_published_uint8':raise ValueError('Require optical RGB before and published grayscale SAR after; no generic modality substitution')
        path=local_file(obs.get('path'),p.parent);files.add(path)
        a,v,g=raster(path,reference=grid);grid=grid or g
        if a.shape[0]!=count or a.shape[1:]!=(1024,1024):raise ValueError('Require native1024x1024 BRIGHT-format RGB before and one-band SAR after')
        with rasterio.open(path) as ds:
            if any(dtype!='uint8' for dtype in ds.dtypes):raise ValueError('Published BRIGHT uint8 display-scale inputs required; raw physical SAR unsupported')
        v&=quality(obs.get('valid_mask'),p.parent,grid,files)
        if phase=='after':a=np.repeat(a,3,axis=0)
        images.append(((np.where(v[None],a,0)-MEAN)/STD).astype(np.float32));joint=v if joint is None else joint&v
    if not joint.any():raise ValueError('No jointly valid pixels')
    return p,m,files,grid,images,joint

def build_model():
    from mcp_services.mambascd_second.backend import import_network
    import_network()
    from changedetection.models.ChangeMambaMMBDA import ChangeMambaMMBDA
    return ChangeMambaMMBDA(output_building=2,output_damage=4,pretrained=None,
        patch_size=4,in_chans=3,num_classes=1000,depths=[2,2,4,2],dims=96,
        ssm_d_state=1,ssm_ratio=2.,ssm_dt_rank='auto',ssm_act_layer='silu',ssm_conv=3,ssm_conv_bias=False,ssm_drop_rate=0.,ssm_init='v0',forward_type='v3noz',mlp_ratio=4.,mlp_act_layer='gelu',mlp_drop_rate=0.,gmlp=False,drop_path_rate=.2,patch_norm=True,norm_layer='ln',downsample_version='v3',patchembed_version='v2',use_checkpoint=False)

def run_manifest(analysis_manifest,output_dir):
    started=time.perf_counter();p,m,files,grid,images,valid=prepare_inputs(analysis_manifest)
    weight=ROOT/'RS-Weight/changemamba_bright/ckpt_ChangeMamba_bright_standard_ML_split.pth';meta=read_json(Path(__file__).with_name('checkpoint.json'))
    if not weight.is_file() or sha256(weight)!=meta['sha256']:raise ValueError('Pinned BRIGHT standard ML split checkpoint missing or checksum mismatch')
    torch.set_num_threads(int(os.environ.get('RS_NUM_THREADS','4')));device=os.environ.get('RS_DEVICE','auto');device=('cuda:0' if torch.cuda.is_available() else 'cpu') if device=='auto' else device
    model=build_model();state=torch.load(weight,map_location='cpu',weights_only=True)
    from mcp_services.mambascd_second.backend import strict_load
    loading=strict_load(model,state);model.to(device).eval()
    with torch.inference_mode():building_logits,damage_logits=model(*(torch.from_numpy(a)[None].to(device) for a in images))
    if building_logits.shape!=(1,2,1024,1024) or damage_logits.shape!=(1,4,1024,1024) or not all(torch.isfinite(x).all() for x in (building_logits,damage_logits)):raise RuntimeError('Invalid BRIGHT output logits')
    building=building_logits.argmax(1)[0].cpu().numpy().astype(np.uint8);damage=damage_logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
    # Preserve both independent author heads. Do not silently erase damage using
    # predicted localization: disagreement is evidence for subsequent review.
    building[~valid]=255;damage[~valid]=255
    run_id,d=output_directory(output_dir,'changemamba_bright',files)
    artifacts=[write_raster(d,'building_mask',building,grid,255,{'0':'background','1':'building','255':'invalid'}),
        write_raster(d,'damage_classes',damage,grid,255,{'0':'background','1':'intact','2':'damaged','3':'destroyed','255':'invalid'}),
        write_raster(d,'mask_label',np.where(valid,np.isin(damage,[2,3]),255).astype(np.uint8),grid,255,{'0':'other','1':'damage_candidate','255':'invalid'}),write_raster(d,'valid_mask',valid.astype(np.uint8),grid,None)]
    return finish(run_id,d,f'{int(np.isin(damage,[2,3]).sum())} damage-candidate pixels from BRIGHT-format optical/SAR inputs.',artifacts,
        {'damage_pixels':int(np.isin(damage,[2,3]).sum()),'valid_pixels':int(valid.sum()),'localization_damage_disagreement_pixels':int((valid&(building==0)&(damage>0)).sum()),'checkpoint_loading':loading},
        ['Specialized BRIGHT uint8 optical/SAR benchmark profile; raw SAR sigma0 or arbitrary sensor pairs are unsupported.','Damage predictions and localization are separate heads and can disagree; no instance-level damage grade is guaranteed.','Portable selective scan follows the existing MambaSCD reference implementation; native CUDA graph equivalence and independent scene accuracy remain unverified.'],
        {'algorithm':'ChangeMambaMMBDA-Tiny','training_dataset':'BRIGHT standard ML split','device':str(device),'checkpoint':meta,'scan_backend':'portable torch affine-prefix selective scan','input_source':m.get('source',{'kind':'unspecified'}),'independent_domain_accuracy_validated':False,'source_commit':'9ce9cec13f9ea14bc0ad91f071577ec9b3a97983','sources':['https://zenodo.org/records/15479555','https://github.com/ChenHongruixuan/ChangeMamba']},started,files)
