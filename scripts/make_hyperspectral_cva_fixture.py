"""Construct T15 explicit-wavelength synthetic cubes; not hyperspectral scene GT."""
from pathlib import Path
import json
import sys
import numpy as np
import rasterio
from rasterio.transform import from_origin
ROOT=Path(__file__).resolve().parents[1]


def create_fixture(directory):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    rows,cols=np.indices((48,64),dtype=np.float32)
    before=np.stack([.15+i*.012+rows*.0001+cols*.00005 for i in range(16)]).astype(np.float32)
    after=before.copy();after[:,10:20,8:20]+=.05;after[:,28:36,40:47]-=.08
    # Large difference only in a bad band: it must not produce valid candidates.
    after[2,20:24,20:24]+=.8
    before[:,40:42,4:7]=-9999
    qb=np.ones((48,64),np.uint8);qb[:4,:6]=0
    qa=np.ones_like(qb);qa[10:12,8:11]=0
    profile={'driver':'GTiff','height':48,'width':64,'crs':'EPSG:32650','transform':from_origin(500000,3200000,30,30),'compress':'deflate'}
    for name,values in [('before',before),('after',after)]:
        with rasterio.open(directory/f'{name}.tif','w',**profile,count=16,dtype='float32',nodata=-9999) as d:
            d.write(values)
            for i in range(16):d.set_band_description(i+1,f'HS_B{i+1:03d}')
    for name,values in [('before',qb),('after',qa)]:
        with rasterio.open(directory/f'{name}_valid.tif','w',**profile,count=1,dtype='uint8',nodata=None) as d:d.write(values,1)
    manifest={'schema_version':'0.1','task':'hyperspectral_cva',
        'band_policy':{'good_band_strategy':'intersection','exclude_band_ids':['B012']},
        'normalization':{'method':'physical_reflectance'},'policy_path':'policy.json',
        'source':{'kind':'synthetic','real_scene':False,'ground_truth':None,
            'description':'48x64,16 constructed spectral bands and known numerical perturbations. Not real HSI observations or semantic change GT.'}}
    for phase,observed in [('before','2023-01-01'),('after','2023-07-01')]:
        manifest[phase]={'date':observed,'sensor':'SYNTHETIC_HSI_NOT_A_REAL_SENSOR','sensor_type':'hyperspectral',
            'processing_level':'surface_reflectance','radiometric_harmonization_id':'synthetic-physical-reflectance-v1',
            'valid_mask':f'{phase}_valid.tif','bands':[{'path':f'{phase}.tif','band':i+1,'band_id':f'B{i+1:03d}',
                'wavelength_nm':450+i*10,'fwhm_nm':10,'scale':1,'offset':0,'unit':'surface_reflectance',
                'good_band':i not in ([2] if phase=='before' else [9])} for i in range(16)]}
    policy=json.loads((ROOT/'configs/policies/hyperspectral_cva_research_v1.json').read_text())
    (directory/'policy.json').write_text(json.dumps(policy,indent=2)+'\n',encoding='utf-8')
    path=directory/'analysis_manifest.json';path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    return path


if __name__=='__main__':print(create_fixture(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'RS-Dataset/mcp-smoke/t15'))
