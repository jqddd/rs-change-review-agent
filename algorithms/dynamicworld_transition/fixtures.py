"""Generate explicit synthetic GeoTIFF fixtures, never exposed as MCP tools."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from .inference import BANDS, DATASET, sha256


def make_fixture(directory: Path) -> Path:
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    size = (16,16)
    profile={'driver':'GTiff','width':16,'height':16,'crs':'EPSG:32649',
        'transform':from_origin(500000,3000000,10,10),'nodata':None,'compress':'deflate'}
    observations=[]
    for period,year in [('before',2022),('after',2023)]:
        for month in (6,7,8):
            labels=np.full(size,1,dtype=np.uint8)
            labels[0:8,0:8]=4 if period=='before' else 6
            labels[4:8,0:4]=4 if period=='before' else 7  # harvest-like bare soil.
            labels[4:8,4:8]=6  # already built before the comparison.
            labels[0:4,4:8]=4 if period=='before' or month!=6 else 6  # transient built.
            labels[8:12,0:8]=4 if period=='before' else 6
            probability=np.full((9,*size),.05/8,dtype=np.float32)
            for cls in range(9):
                probability[cls,labels==cls]=.95
            valid=np.ones(size,dtype=np.uint8)
            if period=='after':
                valid[8:12,0:4]=0
                if month!=8:
                    valid[8:12,4:8]=0
            day=f'{year}-{month:02}-01'
            probability_path=directory/f'{period}_{day}_probabilities.tif'
            quality_path=directory/f'{period}_{day}_valid.tif'
            with rasterio.open(probability_path,'w',count=9,dtype='float32',**profile) as dataset:
                dataset.write(probability)
                for band,name in enumerate(BANDS,1):dataset.set_band_description(band,name)
            with rasterio.open(quality_path,'w',count=1,dtype='uint8',**profile) as dataset:
                dataset.write(valid,1)
            observations.append({'id':f'synthetic_{period}_{day}','date':day,'period':period,
                'probabilities':str(probability_path),'valid_mask':str(quality_path)})
    expected=np.zeros(size,np.uint8);expected[:4,:4]=1;expected[8:12,:8]=255
    with rasterio.open(directory/'expected_candidate.tif','w',count=1,dtype='uint8',**{**profile,'nodata':255}) as dataset:
        dataset.write(expected,1)
    policy=Path(__file__).resolve().parent/'policies/experimental_v1.json'
    manifest={'schema_version':'0.1','dataset':DATASET,'probability_band_order':BANDS,
        'policy_path':str(policy),'policy_sha256':sha256(policy),
        'source':{'kind':'synthetic_fixture','description':'Program-created probability GeoTIFFs, not real Dynamic World products. Covers stable crop-to-built, harvest-like bare soil, transient built, pre-existing built and cloud/insufficient observations. No real-world GT.'},
        'windows':{'before':{'start':'2022-06-01','end':'2022-08-31'},'after':{'start':'2023-06-01','end':'2023-08-31'}},
        'observations':observations}
    path=directory/'analysis_manifest.json';path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (directory/'source.json').write_text(json.dumps({'kind':'synthetic_fixture','real_world_accuracy_evidence':False,
        'expected_candidate_pixels':16,'expected_invalid_pixels':32,'policy_status':'experimental_unvalidated',
        'probability_band_order':BANDS,'grid':'EPSG:32649 10m; artificial location and content'},indent=2),encoding='utf-8')
    return path


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    print(make_fixture(parser.parse_args().directory))
