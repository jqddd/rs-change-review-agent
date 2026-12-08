"""Official Prithvi EO2 300M + UNet BurnScars task in isolated CPU runtime."""
from datetime import date
import json,os,time
from pathlib import Path
import numpy as np
from algorithms.multidomain_common import *
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
BANDS=['BLUE','GREEN','RED','NIR_NARROW','SWIR_1','SWIR_2']
MEAN=np.array([.033349706741586264,.05701185520536176,.05889748132001316,.2323245113436119,.1972854853760658,.11944914225186566],np.float32)[:,None,None]
STD=np.array([.02269135568823774,.026807560223070237,.04004109844362779,.07791732423672691,.08708738838140137,.07241979477437814],np.float32)[:,None,None]

def prepare_inputs(value):
    p,m=manifest(value,'prithvi_burn_scars');obs=m.get('observation',{})
    try:date.fromisoformat(obs['date'])
    except (KeyError,ValueError,TypeError) as exc:raise ValueError('ISO observation date required') from exc
    if obs.get('sensor') not in ('HLS.S30','HLS.L30') or obs.get('unit')!='surface_reflectance' or obs.get('band_ids')!=BANDS or obs.get('processing_profile')!='HLS_BurnScars':raise ValueError('Require HLS S30/L30 six-band surface-reflectance BurnScars profile, not RGB, dNBR or generic S2 bands')
    files={p};path=local_file(obs.get('path'),p.parent);files.add(path);a,valid,grid=raster(path,obs.get('bands'))
    if a.shape!=(6,512,512):raise ValueError('Native512x512 six-band HLS input required; no resizing or silent band selection')
    a=a*finite(obs.get('scale'),'scale',1e-12,100)+finite(obs.get('offset'),'offset',-100,100)
    valid&=quality(obs.get('valid_mask'),p.parent,grid,files)
    if not valid.any() or np.any((a[:,valid]<-.1)|(a[:,valid]>1.5)):raise ValueError('No valid input or reflectance outside[-0.1,1.5]')
    return p,m,files,grid,((np.where(valid[None],a,0)-MEAN)/STD).astype(np.float32),valid

def load_model():
    os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE','1')
    os.environ.setdefault('HF_HUB_OFFLINE','1')
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'work/mcp-temp/matplotlib'))
    import torch,yaml
    # Use the author-published pinned config, overriding initialization only:
    # full task weights make an extra foundation-backbone download unnecessary.
    from terratorch.models.encoder_decoder_factory import EncoderDecoderFactory
    config=yaml.safe_load((HERE/'burn_scars_config.yaml').read_text());args=config['model']['init_args']['model_args'];args['backbone_pretrained']=False
    model=EncoderDecoderFactory().build_model(task='segmentation',**args)
    weight=ROOT/'RS-Weight/prithvi_burn/Prithvi_EO_V2_300M_BurnScars.pt';meta=read_json(HERE/'checkpoint.json')
    if not weight.is_file() or sha256(weight)!=meta['sha256']:raise ValueError('Pinned official BurnScars task checkpoint missing or checksum mismatch')
    checkpoint=torch.load(weight,map_location='cpu',weights_only=True);state=checkpoint['state_dict']
    if not all(k.startswith('model.') for k in state):raise ValueError('Unexpected non-model checkpoint state entries; audit required')
    model.load_state_dict({k.removeprefix('model.'):v for k,v in state.items()},strict=True)
    return model.eval(),meta,len(state)

def run_manifest(analysis_manifest,output_dir):
    started=time.perf_counter();p,m,files,grid,a,valid=prepare_inputs(analysis_manifest)
    if os.environ.get('RS_DEVICE','auto') not in ('auto','cpu'):raise ValueError('This isolated Prithvi profile is CPU-only; select --device cpu or auto')
    import torch
    torch.set_num_threads(int(os.environ.get('RS_NUM_THREADS','4')));model,meta,count=load_model()
    with torch.inference_mode():logits=model(torch.from_numpy(a)[None]).output
    if logits.shape!=(1,2,512,512) or not torch.isfinite(logits).all():raise RuntimeError('Invalid Prithvi BurnScars logits')
    mask=logits.argmax(1)[0].cpu().numpy().astype(np.uint8);mask[~valid]=255
    run_id,d=output_directory(output_dir,'prithvi_burn',files)
    artifacts=[write_raster(d,'mask_label',mask,grid,255,{'0':'not_burned','1':'burn_scar_candidate','255':'invalid'}),write_raster(d,'valid_mask',valid.astype(np.uint8),grid,None)]
    return finish(run_id,d,f'{int((mask==1).sum())} single-date burn-scar candidate pixels.',artifacts,
        {'candidate_pixels':int((mask==1).sum()),'valid_pixels':int(valid.sum()),'checkpoint_loaded_tensors':count,'missing_keys':[],'unexpected_keys':[]},
        ['Single-date burn-scar segmentation is not dated burn CHANGE, burn severity or an independently verified fire event.','Cloud/smoke/NoData quality mask is supplied by the caller; its correctness is not validated by this model.','Published benchmark accuracy has not been reproduced by this integration.'],
        {'algorithm':'Prithvi EO2 300M + UNetDecoder BurnScars','training_dataset':'HLS BurnScars author splits','device':'cpu','checkpoint':meta,'preprocessing':'physical reflectance normalized with author BurnScars task mean/std; no heuristic scale inference','input_source':m.get('source',{'kind':'unspecified'}),'independent_domain_accuracy_validated':False,'sources':['https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars']},started,files)
