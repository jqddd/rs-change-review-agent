"""Create explicitly synthetic optical shapes for T18 runtime/point checks, no GT."""
from pathlib import Path
import json
import sys
import numpy as np
from PIL import Image,ImageDraw
import rasterio
from rasterio.transform import from_origin
ROOT=Path(__file__).resolve().parents[1]


def create_fixture(directory):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(18)
    base=np.zeros((256,256,3),np.int16);base[:]=[78,108,65]
    base+=rng.integers(-10,11,base.shape,dtype=np.int16)
    a=Image.fromarray(np.clip(base,0,255).astype(np.uint8),'RGB');draw=ImageDraw.Draw(a)
    draw.rectangle((28,38,90,92),fill=(180,180,175),outline=(30,30,30),width=3)
    draw.line((28,65,90,65),fill=(100,100,110),width=3)
    draw.rectangle((15,206,245,227),fill=(125,122,116))
    draw.ellipse((28,120,74,166),fill=(25,70,30),outline=(10,35,20),width=2)
    b=a.copy();draw=ImageDraw.Draw(b)
    draw.rectangle((140,100,204,164),fill=(220,160,140),outline=(30,30,30),width=3)
    draw.line((140,132,204,132),fill=(140,65,50),width=4)
    grid={'driver':'GTiff','height':256,'width':256,'crs':'EPSG:32650','transform':from_origin(500000,3200000,1,1),'compress':'deflate'}
    for name,image in [('before',a),('after',b)]:
        with rasterio.open(directory/f'{name}.tif','w',**grid,count=3,dtype='uint8',photometric='RGB',nodata=None) as d:d.write(np.array(image).transpose(2,0,1))
        with rasterio.open(directory/f'{name}_valid.tif','w',**grid,count=1,dtype='uint8',nodata=None) as d:d.write(np.ones((256,256),np.uint8),1)
    m={'schema_version':'0.1','task':'anychange_optical','policy_path':'policy.json',
        'source':{'kind':'synthetic','real_scene':False,'ground_truth':None,'description':'Constructed color/shape scene with a rectangle perturbation. No real optical observation, object semantic labels or change GT.'}}
    for name,observed in [('before','2022-06-01'),('after','2023-06-01')]:
        m[name]={'path':f'{name}.tif','date':observed,'sensor_type':'optical','band_order':['R','G','B'],'unit':'digital_number_0_255','valid_mask':f'{name}_valid.tif'}
    policy=json.loads((ROOT/'configs/policies/anychange_research_v1.json').read_text(encoding='utf-8'))
    (directory/'policy.json').write_text(json.dumps(policy,indent=2)+'\n',encoding='utf-8')
    path=directory/'analysis_manifest.json';path.write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8')
    m['point']={'x':172,'y':132,'temporal':'after','coordinate_system':'pixel_xy_zero_based'}
    (directory/'point_manifest.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8')
    m['point']['x']=256
    (directory/'invalid_point_manifest.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8')
    return path


if __name__=='__main__':print(create_fixture(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'RS-Dataset/mcp-smoke/t18'))
