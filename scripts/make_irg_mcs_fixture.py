"""Synthetic cross-modal inputs for native IRG-McS integration checks, not GT."""
from pathlib import Path
import json
import sys
import numpy as np
import rasterio
from rasterio.transform import from_origin

ROOT=Path(__file__).resolve().parents[1]

def create_fixture(directory):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    size=128;y,x=np.indices((size,size),dtype=np.float64);rng=np.random.default_rng(1381)
    surface=.5+.14*np.sin(x/8)+.12*np.cos(y/9)+.04*rng.normal(size=(size,size))
    before=np.stack([surface,.3+.4*surface+.08*np.sin((x+y)/12),.8-.5*surface+.05*np.cos(y/5)]).astype(np.float32)
    after=(.04+.45*surface**2+.008*rng.random((size,size))).astype(np.float32)
    after[40:72,52:84]=.5-.25*surface[40:72,52:84]
    grid={'driver':'GTiff','width':size,'height':size,'crs':'EPSG:32650','transform':from_origin(500000,3200000,10,10),'compress':'deflate'}
    for name,values in [('before',before),('after',after[None])]:
        with rasterio.open(directory/f'{name}.tif','w',**grid,count=values.shape[0],dtype='float32',nodata=-9999) as dataset:dataset.write(values)
    for phase in ('before','after'):
        with rasterio.open(directory/f'{phase}_valid.tif','w',**grid,count=1,dtype='uint8') as dataset:dataset.write(np.ones((size,size),np.uint8),1)
    policy={'profile_id':'irg-mcs-synthetic-smoke-v1','method':'official_irg_mcs_v2','calibration_status':'experimental','superpixels':400,'iterations':2,'lambda':.05,'rng_seed':71}
    (directory/'policy.json').write_text(json.dumps(policy,indent=2)+'\n',encoding='utf-8')
    observations=[]
    for name,day,modality,count,unit in [('before','2023-06-01','optical',3,'reflectance'),('after','2023-07-01','sar',1,'linear_power')]:
        observations.append({'date':day,'sensor':f'synthetic_{modality}','modality':modality,
            'bands':[{'path':f'{name}.tif','band':band,'scale':1,'offset':0,'unit':unit} for band in range(1,count+1)],'valid_mask':f'{name}_valid.tif'})
    manifest={'schema_version':'0.1','task':'heterogeneous_irg_mcs','before':observations[0],'after':observations[1],'policy_path':'policy.json',
        'source':{'kind':'synthetic','real_event':False,'ground_truth':None,'description':'128x128 optical-like and positive linear-power SAR-like arrays on an invented 10m projected grid. Only native integration and coordinate checks; perturbation is not a real change label.'}}
    path=directory/'analysis_manifest.json';path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8');return path

if __name__=='__main__':print(create_fixture(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'RS-Dataset/mcp-smoke/t13'))
