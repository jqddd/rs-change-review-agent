"""Create explicitly synthetic calibrated SAR/quality fixtures; no real-scene GT."""
import json
from pathlib import Path
import sys

import numpy as np
import rasterio
from rasterio.transform import from_origin

ROOT=Path(__file__).resolve().parents[1]


def create_fixture(directory):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    shape=(48,64)
    before=np.full(shape,-12,dtype=np.float32)
    after=before.copy()
    after[10:20,8:20]=-6      # 120 brighter pixels.
    after[28:36,40:52]=-20   # 96 darker pixels.
    before[40:42,4:7]=-9999  # Six absent pre observations.
    qa_before=np.ones(shape,np.uint8);qa_before[:4,:6]=0
    qa_after=np.ones(shape,np.uint8);qa_after[10:12,8:11]=0
    profile={'driver':'GTiff','height':shape[0],'width':shape[1],'crs':'EPSG:32650',
             'transform':from_origin(500000,3200000,10,10),'count':1,'compress':'deflate'}
    for name,values in [('before',before),('after',after)]:
        with rasterio.open(directory/f'{name}.tif','w',**profile,dtype='float32',nodata=-9999) as dataset:
            dataset.write(values,1);dataset.set_band_description(1,'VV_sigma0_db')
    for name,values in [('before_valid',qa_before),('after_valid',qa_after)]:
        with rasterio.open(directory/f'{name}.tif','w',**profile,dtype='uint8',nodata=None) as dataset:
            dataset.write(values,1)
    policy=json.loads((ROOT/'configs/policies/sar_change_research_v1.json').read_text(encoding='utf-8'))
    (directory/'policy.json').write_text(json.dumps(policy,indent=2)+'\n',encoding='utf-8')
    observations=[]
    for name,observed in [('before','2023-07-01'),('after','2023-07-13')]:
        observations.append({'path':f'{name}.tif','band':1,'scale':1,'offset':0,
            'valid_mask':f'{name}_valid.tif','date':observed,'sensor':'Sentinel-1',
            'polarization':'VV','frequency_band':'C','instrument_mode':'IW',
            'orbit_direction':'ASCENDING','relative_orbit':44,
            'geometry_id':'synthetic-aligned-s1-iw-track44-grid-v1','calibration':'sigma0',
            'units':'db','radiometric_calibrated':True,'terrain_corrected':True,
            'source_id':f'synthetic-{name}-not-a-real-sar-scene'})
    manifest={'schema_version':'0.1','task':'sar_general_change','before':observations[0],
        'after':observations[1],'policy_path':'policy.json',
        'source':{'kind':'synthetic','real_event':False,'ground_truth':None,
            'description':'48x64 projected toy SAR dB arrays with known signed differences and quality exclusions. Not real radar observations or semantic event GT.'}}
    path=directory/'analysis_manifest.json'
    path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    return path


if __name__=='__main__':
    print(create_fixture(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'RS-Dataset/mcp-smoke/t12'))
