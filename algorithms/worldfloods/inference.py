"""WorldFloods V2 BGRI water/cloud logits and paired newly-water candidates."""
from datetime import date
import json, os, time
from pathlib import Path
import numpy as np
from algorithms.multidomain_common import *

ROOT=Path(__file__).resolve().parents[2]
MEAN=np.array([3758.07467509,3238.08247208,3418.90147615,3981.96268494],np.float32)[:,None,None]
STD=np.array([2794.09579088,2549.4940614,2811.78109878,2500.47885249],np.float32)[:,None,None]

def prepare_inputs(value):
    p,m=manifest(value,'worldfloods_water_pair');dated_pair(m)
    if m.get('aligned') is not True:raise ValueError('aligned=true required; no image alignment estimated')
    files={p};prepared=[];grid=None
    for phase in ('before','after'):
        obs=m[phase]
        if obs.get('sensor')!='Sentinel-2' or obs.get('processing_level')!='L1C' or obs.get('band_ids')!=['B02','B03','B04','B08'] or obs.get('unit')!='toa_reflectance':raise ValueError('Require Sentinel-2 L1C TOA reflectance, explicitly ordered B02/B03/B04/B08, not RGB display images')
        path=local_file(obs.get('path'),p.parent);files.add(path);a,v,g=raster(path,obs.get('bands'),grid);grid=grid or g
        if len(a)!=4 or not all(64<=s<=512 and s%8==0 for s in a.shape[1:]):raise ValueError('Exactly4 bands; native H,W64..512 divisible by8 required')
        a=a*finite(obs.get('scale'),'scale',1e-12,100)+finite(obs.get('offset'),'offset',-100,100)
        v&=quality(obs.get('valid_mask'),p.parent,grid,files)
        if not v.any() or np.any((a[:,v]<0)|(a[:,v]>1.5)):raise ValueError('No valid input or reflectance outside[0,1.5]')
        # Official normalization is in the S2 0..10000 reflectance scale.
        normalized=(np.where(v[None],a,0)*10000-MEAN)/STD;prepared.append((normalized.astype(np.float32),v))
    policy=m.get('policy',{})
    if policy.get('calibration_status')!='experimental':raise ValueError('Experimental cloud/water decision policy required')
    for k in ('water_probability_threshold','cloud_probability_threshold'):finite(policy.get(k),k,.01,.99)
    return p,m,files,grid,prepared,policy

def run_manifest(analysis_manifest,output_dir):
    import torch
    started=time.perf_counter();p,m,files,grid,prepared,policy=prepare_inputs(analysis_manifest)
    weight=ROOT/'RS-Weight/worldfloods/model.pt';expected='f2ffb06e3d2ed71501267492e2b253548ddc113e95f40f19367e97734689f5b8'
    if not weight.is_file() or sha256(weight)!=expected:raise ValueError('Pinned official WorldFloods BGRI model.pt missing or checksum mismatch')
    from .vendor.unets import UNet
    torch.set_num_threads(int(os.environ.get('RS_NUM_THREADS','4')));device=os.environ.get('RS_DEVICE','auto');device=('cuda:0' if torch.cuda.is_available() else 'cpu') if device=='auto' else device
    model=UNet(4,2);state=torch.load(weight,map_location='cpu',weights_only=True)
    if not all(k.startswith('network.') for k in state):raise ValueError('Unexpected WorldFloods checkpoint structure')
    model.load_state_dict({k.removeprefix('network.'):v for k,v in state.items()},strict=True);model.to(device).eval()
    outputs=[]
    with torch.inference_mode():
        for array,v in prepared:
            logits=model(torch.from_numpy(array)[None].to(device))
            if logits.shape!=(1,2,*v.shape) or not torch.isfinite(logits).all():raise RuntimeError('Invalid WorldFloods logits')
            probability=torch.sigmoid(logits)[0].cpu().numpy();cloud,water=probability
            usable=v&(cloud<policy['cloud_probability_threshold']);outputs.append((cloud,water,usable))
    run_id,d=output_directory(output_dir,'worldfloods',files);artifacts=[]
    for phase,((_,v),(cloud,water,usable)) in zip(('before','after'),zip(prepared,outputs)):
        for kind,a in [('cloud_probability',cloud),('water_probability',water)]:artifacts.append(write_raster(d,kind+'_'+phase,np.where(v,a,NODATA).astype(np.float32),grid,NODATA))
        labels=np.where(usable,water>=policy['water_probability_threshold'],255).astype(np.uint8)
        artifacts.append(write_raster(d,'water_mask_'+phase,labels,grid,255,{'0':'land','1':'water','255':'cloud_or_invalid'}))
    valid=outputs[0][2]&outputs[1][2];new=valid&(outputs[0][1]<policy['water_probability_threshold'])&(outputs[1][1]>=policy['water_probability_threshold'])
    artifacts.extend([write_raster(d,'mask_label',np.where(valid,new,255).astype(np.uint8),grid,255,{'0':'not_new_water','1':'new_water_candidate','255':'invalid_or_cloud'}),write_raster(d,'valid_mask',valid.astype(np.uint8),grid,None)])
    return finish(run_id,d,f'{int(new.sum())} newly-water candidate pixels between the two dates.',artifacts,
        {'candidate_pixels':int(new.sum()),'jointly_clear_valid_pixels':int(valid.sum()),'policy':policy,'checkpoint_loaded_tensors':len(state)},
        ['WorldFloods predicts per-date water and clouds; differencing produces new-water candidates, not verified flood attribution.','Sigmoid outputs are not calibrated confidence. Shadows, seasonality, reservoirs and domain shift require review.','S2L1C reflectance and co-registration/QA are caller responsibilities.'],
        {'algorithm':'WorldFloodsV2 UNet BGRI','training_dataset':'WorldFloodsV2','weight_path':str(weight),'weight_sha256':expected,'device':str(device),'model_source_commit':'192426c7286315b59a2f52c7a9cdebe589242de2','band_order':['B02','B03','B04','B08'],'input_source':m.get('source',{'kind':'unspecified'}),'independent_domain_accuracy_validated':False,'license':'Model/data CC-BY-NC-4.0; source LGPL-3.0','sources':['https://huggingface.co/isp-uv-es/ml4floods','https://github.com/spaceml-org/ml4floods']},started,files)
