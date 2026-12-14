"""Official single-date Landslide4Sense U-Net on prepared benchmark HDF5."""
import json,os,time
from pathlib import Path
import numpy as np
from algorithms.multidomain_common import *

ROOT=Path(__file__).resolve().parents[2]
MEAN=np.array([-.4914,-.3074,-.1277,-.0625,.0439,.0803,.0644,.0802,.3000,.4082,.0823,.0516,.3338,.7819],np.float32)[:,None,None]
STD=np.array([.9325,.8775,.8860,.8869,.8857,.8418,.8354,.8491,.9061,1.6072,.8848,.9232,.9018,1.2913],np.float32)[:,None,None]
BANDS=['B1','B2','B3','B4','B5','B6','B7','B8','B9','B10','B11','B12','ALOS_slope','ALOS_DEM']

def prepare_inputs(value):
    import h5py
    p,m=manifest(value,'landslide4sense')
    if m.get('data_profile')!='official_landslide4sense_h5' or m.get('band_ids')!=BANDS:raise ValueError('Official Landslide4Sense prepared14-band HDF5 profile required; raw S2/DEM cannot substitute without reproducing dataset preparation')
    path=local_file(m.get('image_path'),p.parent)
    if path.stat().st_size>10_000_000:raise ValueError('Prepared HDF5 patch exceeds10MB')
    with h5py.File(path,'r') as f:
        if 'img' not in f or f['img'].shape!=(128,128,14):raise ValueError('Require HDF5 img dataset128x128x14')
        a=np.asarray(f['img'],np.float32).transpose(2,0,1)
    if not np.isfinite(a).all():raise ValueError('All benchmark patch values must be finite; no implicit missing-value fill')
    return p,m,path,(a-MEAN)/STD

def run_manifest(analysis_manifest,output_dir):
    started=time.perf_counter();p,m,path,a=prepare_inputs(analysis_manifest)
    weight=ROOT/'RS-Weight/landslide4sense/batch3500_F1_7396.pth';audit_path=Path(__file__).with_name('checkpoint.json')
    if not weight.is_file() or not audit_path.is_file():raise ValueError('Official Landslide4Sense checkpoint unavailable locally. The published IARAI Nextcloud link currently fails TLS; supply and audit the official batch3500_F1_7396.pth first. No random-weight prediction is returned.')
    meta=read_json(audit_path)
    if sha256(weight)!=meta.get('sha256'):raise ValueError('Landslide4Sense checkpoint checksum mismatch')
    import torch,h5py
    from .vendor.networks import unet
    torch.set_num_threads(int(os.environ.get('RS_NUM_THREADS','4')));device=os.environ.get('RS_DEVICE','auto');device=('cuda:0' if torch.cuda.is_available() else 'cpu') if device=='auto' else device
    model=unet(n_classes=2);state=torch.load(weight,map_location='cpu',weights_only=True);model.load_state_dict(state,strict=True);model.to(device).eval()
    with torch.inference_mode():logits=model(torch.from_numpy(a.copy())[None].to(device))
    if logits.shape!=(1,2,128,128) or not torch.isfinite(logits).all():raise RuntimeError('Invalid Landslide4Sense logits')
    mask=logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
    run_id,d=output_directory(output_dir,'landslide4sense',{p,path});target=d/'mask_label.h5'
    with h5py.File(target,'w') as f:f.create_dataset('mask',data=mask)
    from PIL import Image
    viz=d/'mask_viz.png';Image.fromarray(mask*255).save(viz)
    return finish(run_id,d,f'{int(mask.sum())} single-date landslide-candidate pixels.',
        [{'kind':'mask_label','path':str(target),'format':'HDF5','dataset':'mask','labels':{'0':'non_landslide','1':'landslide_candidate'},'georeferencing':None,'coordinate_system':'pixel'}, {'kind':'mask_viz','path':str(viz)}],
        {'candidate_pixels':int(mask.sum()),'total_pixels':int(mask.size),'checkpoint_loaded_tensors':len(state)},
        ['Single-date segmentation does not establish when a landslide occurred or whether it is new.','The original benchmark HDF5 does not expose georeferencing; outputs use patch pixel coordinates.'],
        {'algorithm':'Landslide4Sense official U-Net','training_dataset':'Landslide4Sense2022','device':str(device),'checkpoint':meta,'input_source':m.get('source',{'kind':'unspecified'}),'independent_domain_accuracy_validated':False,'sources':['https://github.com/iarai/Landslide4Sense-2022']},started,{p,path})
