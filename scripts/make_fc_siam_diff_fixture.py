"""Synthetic T14 scene contexts and a georeferenced inference window; no urban GT."""
from pathlib import Path
import json
import sys
import numpy as np
import rasterio
from rasterio.transform import from_origin
ROOT=Path(__file__).resolve().parents[1]


def create_fixture(directory):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    profile=json.loads((ROOT/'algorithms/fc_siam_diff/checkpoint.json').read_text(encoding='utf-8'))
    rows,cols=np.indices((128,144),dtype=np.float32)
    before=np.stack([700+i*280+rows*.6+cols*.3 for i in range(13)]).astype(np.float32)
    after=before.copy();after[:3,30:46,60:90]+=700;after[3,30:46,60:90]*=.6
    for values in (before,after):values[:,80:82,100:103]=-9999
    qa_before=np.ones((128,144),np.uint8);qa_before[20:24,30:35]=0
    qa_after=np.ones_like(qa_before);qa_after[50:53,70:74]=0
    grid={'driver':'GTiff','height':128,'width':144,'crs':'EPSG:32650','transform':from_origin(500000,3200000,10,10),'compress':'deflate'}
    for phase,values in [('before',before),('after',after)]:
        with rasterio.open(directory/f'{phase}.tif','w',**grid,count=13,dtype='float32',nodata=-9999) as target:
            target.write(values)
            for i,name in enumerate(profile['bands'],1):target.set_band_description(i,name)
    for phase,quality in [('before',qa_before),('after',qa_after)]:
        with rasterio.open(directory/f'{phase}_valid.tif','w',**grid,count=1,dtype='uint8',nodata=None) as target:target.write(quality,1)
    manifest={'schema_version':'0.1','task':'multispectral_urban_change','sensor':'Sentinel-2',
        'normalization_context':{'method':'per_date_scalar_scene_zscore','scene_id':'synthetic-full-context-128x144'},
        'window':{'row_off':16,'col_off':24,'height':96,'width':96},'policy_path':'policy.json',
        'source':{'kind':'synthetic','real_scene':False,'ground_truth':None,'description':'Constructed spectral scene contexts and perturbation only; not an OSCD sample or urban-change annotation.'}}
    for phase,observed in [('before','2023-01-01'),('after','2023-07-01')]:
        manifest[phase]={'date':observed,'processing_level':'L1C','valid_mask':f'{phase}_valid.tif',
            'bands':[{'path':f'{phase}.tif','band':i,'band_name':name,'scale':.0001,'offset':0,'unit':'toa_reflectance','native_resolution_m':resolution}
                for i,(name,resolution) in enumerate(zip(profile['bands'],profile['native_resolution_m']),1)]}
    policy=json.loads((ROOT/'configs/policies/fc_siam_diff_research_v1.json').read_text())
    (directory/'policy.json').write_text(json.dumps(policy,indent=2)+'\n',encoding='utf-8')
    path=directory/'analysis_manifest.json';path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    return path


if __name__=='__main__':
    print(create_fixture(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'RS-Dataset/mcp-smoke/t14'))
