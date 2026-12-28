"""Official six-channel FloodViT KuroSiwo task inference (three SAR dates)."""
from datetime import date
import json,os,time
from pathlib import Path
import numpy as np
from algorithms.multidomain_common import *

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
MEAN=np.array([.0953,.0264],np.float32)[:,None,None]
STD=np.array([.0427,.0215],np.float32)[:,None,None]

def prepare_inputs(value):
    p,m=manifest(value,'floodvit_sar');files={p};grid=None;arrays={};joint=None;dates={};identities=[]
    if m.get('aligned') is not True:raise ValueError('aligned=true required')
    for phase in ('pre_event_1','pre_event_2','post_event'):
        obs=m.get(phase,{})
        try:dates[phase]=date.fromisoformat(obs['date'])
        except (KeyError,ValueError,TypeError) as exc:raise ValueError('Three dated Sentinel-1 GRD acquisitions required') from exc
        if obs.get('sensor')!='Sentinel-1' or obs.get('product')!='GRD' or obs.get('unit')!='sigma0_linear_power' or obs.get('band_ids')!=['VV','VH'] or obs.get('preprocessing_profile')!='kuro_siwo_grd':raise ValueError('Require KuroSiwo-prepared Sentinel-1 GRD sigma0 linear-power VV,VH, not SLC/dB/RGB')
        fields=('orbit_direction','relative_orbit','geometry_id')
        if not all(isinstance(obs.get(k),(int,str)) and not isinstance(obs.get(k),bool) and str(obs[k]).strip() for k in fields):raise ValueError('Orbit direction, relative orbit and common geometry_id required')
        identities.append(tuple(obs[k] for k in fields))
        path=local_file(obs.get('path'),p.parent);files.add(path);a,v,g=raster(path,obs.get('bands'),grid);grid=grid or g
        if a.shape!=(2,224,224):raise ValueError('Native224x224 two-band VV,VH patch required; no resizing')
        v&=quality(obs.get('valid_mask'),p.parent,grid,files)
        if np.any(a[:,v]<0):raise ValueError('SAR linear power cannot be negative')
        # Preserve checkpoint-specific clamp and statistics, rather than current
        # repo defaults that have since changed. Invalid data are masked outputs.
        a=np.clip(np.where(v[None],a,0),0,.15);arrays[phase]=((a-MEAN)/STD).astype(np.float32)
        joint=v if joint is None else joint&v
    if len(set(identities))!=1:raise ValueError('SAR orbit and geometry declarations must match')
    if dates['pre_event_1']==dates['pre_event_2'] or not all(dates[k]<dates['post_event'] for k in ('pre_event_1','pre_event_2')):raise ValueError('Two distinct pre-event observations must precede post-event')
    if not joint.any():raise ValueError('No jointly valid pixels')
    # The official segmentation trainer concatenates POST, PRE1, PRE2, despite
    # the configs.inputs listing PRE1, PRE2, POST. This order is essential.
    return p,m,files,grid,np.concatenate([arrays[x] for x in ('post_event','pre_event_1','pre_event_2')]),joint

def build_model():
    from .vendor.vision_transformer import ViT
    from .vendor.finetuner import FinetunerSegmentation
    encoder=ViT(image_size=224,patch_size=16,num_classes=1000,dim=1024,depth=24,heads=16,mlp_dim=2048,channels=6)
    return FinetunerSegmentation(encoder,configs={'mlp':False,'decoder':True,'num_classes':3,'image_size':224,'finetuning_patch_size':16},pool=False)

def run_manifest(analysis_manifest,output_dir):
    import torch
    started=time.perf_counter();p,m,files,grid,a,valid=prepare_inputs(analysis_manifest)
    weight=ROOT/'RS-Weight/floodvit/floodvit_state_dict.pt';metadata=read_json(HERE/'checkpoint.json')
    if not weight.is_file() or sha256(weight)!=metadata['tensor_checkpoint_sha256']:raise ValueError('Verified tensor-only FloodViT checkpoint missing or mismatch; run prepare_floodvit_checkpoint.py')
    torch.set_num_threads(int(os.environ.get('RS_NUM_THREADS','4')));device=os.environ.get('RS_DEVICE','auto');device=('cuda:0' if torch.cuda.is_available() else 'cpu') if device=='auto' else device
    model=build_model();state=torch.load(weight,map_location='cpu',weights_only=True);model.load_state_dict(state,strict=True);model.to(device).eval()
    with torch.inference_mode():logits=model(torch.from_numpy(a)[None].to(device))
    if tuple(logits.shape)!=(1,3,224,224) or not torch.isfinite(logits).all():raise RuntimeError('Invalid FloodViT logits')
    labels=logits.argmax(1)[0].cpu().numpy().astype(np.uint8);labels[~valid]=255
    run_id,d=output_directory(output_dir,'floodvit',files)
    artifacts=[write_raster(d,'water_classes',labels,grid,255,{'0':'no_water','1':'permanent_water','2':'flood_candidate','255':'invalid'}),
               write_raster(d,'mask_label',np.where(valid,labels==2,255).astype(np.uint8),grid,255,{'0':'other','1':'flood_candidate','255':'invalid'}),write_raster(d,'valid_mask',valid.astype(np.uint8),grid,None)]
    return finish(run_id,d,f'FloodViT predicted {int((labels==2).sum())} flood-candidate pixels.',artifacts,
        {'flood_pixels':int((labels==2).sum()),'permanent_water_pixels':int((labels==1).sum()),'valid_pixels':int(valid.sum()),'checkpoint_loaded_tensors':len(state)},
        ['This checkpoint requires three prepared GRD observations, not a generic two-image pair.','Checkpoint-specific power clamp0.15 and means/std are retained; SLC and other scaling profiles are rejected.','Flood labels are model candidates, not field-verified extents or calibrated confidence.'],
        {'algorithm':'FloodViT','training_dataset':'KuroSiwo RandomEvents','device':str(device),'weight_path':str(weight),'checkpoint':metadata,'input_channel_order':['post_VV','post_VH','pre1_VV','pre1_VH','pre2_VV','pre2_VH'],'source_commit':'4347ed173c4e48f5a9d578bb5fe8453706b08e5e','input_source':m.get('source',{'kind':'unspecified'}),'independent_domain_accuracy_validated':False,'sources':['https://github.com/Orion-AI-Lab/KuroSiwo']},started,files)
