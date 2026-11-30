"""Create explicitly synthetic georeferenced T09 fixtures, not real fire validation data."""
from pathlib import Path
import json
import sys

import numpy as np
import rasterio
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[1]


def create_fixture(directory: Path):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    shape = (32, 48)
    before = np.empty((2, *shape), dtype=np.float32)
    before[0], before[1] = 0.6, 0.2
    after = before.copy()
    after[0, 8:16, 12:24], after[1, 8:16, 12:24] = 0.2, 0.6
    for values in (before, after):
        values[:, 4:6, :3] = 0  # Undefined NBR denominators.
        values[:, -2:, -3:] = -9999
    quality = np.ones(shape, dtype=np.uint8)
    quality[:4, :6] = 0
    after_quality = quality.copy()
    after_quality[8:10, 12:15] = 0
    profile = {'driver':'GTiff','width':shape[1],'height':shape[0],
               'crs':'EPSG:32650','transform':from_origin(500000,4200000,20,20)}
    for name, values in (('before',before),('after',after)):
        with rasterio.open(directory/f'{name}.tif','w',**profile,count=2,dtype='float32',nodata=-9999) as dataset:
            dataset.write(values)
            dataset.set_band_description(1,'B8')
            dataset.set_band_description(2,'B12')
    for name, values in (('before_valid',quality),('after_valid',after_quality)):
        with rasterio.open(directory/f'{name}.tif','w',**profile,count=1,dtype='uint8',nodata=None) as dataset:
            dataset.write(values,1)
    policy = json.loads((ROOT/'configs/policies/dnbr_research_v1.json').read_text())
    (directory/'policy.json').write_text(json.dumps(policy,indent=2),encoding='utf-8')
    observations = []
    for name, date in (('before','2023-06-01'),('after','2023-07-01')):
        observations.append({'date':date,'processing_level':'surface_reflectance',
            'nir':{'path':f'{name}.tif','band':1,'band_name':'B8','scale':1,'offset':0},
            'swir2':{'path':f'{name}.tif','band':2,'band_name':'B12','scale':1,'offset':0},
            'valid_mask':f'{name}_valid.tif'})
    manifest = {'schema_version':'0.1','task':'burn_change_dnbr','sensor':'Sentinel-2',
                'before':observations[0],'after':observations[1],'policy_path':'policy.json',
                'source':{'kind':'synthetic','real_event':False,'ground_truth':'constructed spectral changes only',
                          'description':'32x48, 20m projected toy grid; not real Sentinel-2 imagery or fire accuracy'}}
    path = directory/'analysis_manifest.json'
    path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return path


if __name__=='__main__':
    target = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'RS-Dataset/mcp-smoke/t09'
    print(create_fixture(target))
