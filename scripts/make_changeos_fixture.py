"""Synthetic T11 georeferenced RGB/QA smoke data, not disaster ground truth."""
from pathlib import Path
import json
import sys
import numpy as np
import rasterio
from rasterio.transform import from_origin

ROOT=Path(__file__).resolve().parents[1]

def create_fixture(directory):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    rows,cols=np.indices((1024,1024))
    before=np.stack([60+(cols//16)%40,75+(rows//16)%40,50+((rows+cols)//24)%40]).astype(np.uint8)
    # Artificial blocks and perturbation; no claim they represent actual buildings.
    for y,x in [(150,160),(450,500),(700,300)]:
        before[:,y:y+80,x:x+100]=np.array([180,160,140],dtype=np.uint8)[:,None,None]
    after=before.copy();after[:,450:530,500:600]=np.array([70,65,60],dtype=np.uint8)[:,None,None]
    before_quality=np.ones((1024,1024),dtype=np.uint8);before_quality[:8,:8]=0
    after_quality=np.ones_like(before_quality);after_quality[-8:,-8:]=0
    grid={'driver':'GTiff','height':1024,'width':1024,'crs':'EPSG:32650',
          'transform':from_origin(500000,3200000,.5,.5),'compress':'deflate'}
    for name,image in [('before',before),('after',after)]:
        with rasterio.open(directory/f'{name}.tif','w',**grid,count=3,dtype='uint8',nodata=None) as ds:
            ds.write(image)
            for index,band in enumerate(['R','G','B'],start=1):ds.set_band_description(index,band)
    for name,array in [('before_valid',before_quality),('after_valid',after_quality)]:
        with rasterio.open(directory/f'{name}.tif','w',**grid,count=1,dtype='uint8',nodata=None) as ds:ds.write(array,1)
    policy=json.loads((ROOT/'algorithms/changeos/policy.json').read_text(encoding='utf-8'))
    (directory/'policy.json').write_text(json.dumps(policy,indent=2),encoding='utf-8')
    manifest={'schema_version':'0.1','task':'building_damage_changeos','event_date':'2023-08-01',
        'before':{'path':'before.tif','date':'2023-07-01','band_order':['R','G','B'],
                  'unit':'digital_number_0_255','valid_mask':'before_valid.tif'},
        'after':{'path':'after.tif','date':'2023-08-10','band_order':['R','G','B'],
                 'unit':'digital_number_0_255','valid_mask':'after_valid.tif'},
        'policy_path':'policy.json','source':{'kind':'synthetic','real_event':False,'ground_truth':None,
            'description':'Constructed RGB blocks and pixel values on an assigned 0.5m projected grid, not real imagery, structures or damage annotations.'}}
    path=directory/'analysis_manifest.json';path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return path

if __name__=='__main__':
    print(create_fixture(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'RS-Dataset/mcp-smoke/t11'))
