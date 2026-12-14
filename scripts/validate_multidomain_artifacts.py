"""Inspect actual result rasters/point CSVs against their on-disk source inputs."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import rasterio
from PIL import Image

def main():
    base=ROOT/'reports/multidomain-integration-20261205';cases=json.loads((ROOT/'RS-Dataset/mcp-smoke/multidomain/cases.json').read_text(encoding='utf-8'));records=[]
    for case in cases:
        if 'expected_error' in case:continue
        path=base/'mcp'/case['name']/'invocations.json'
        record=json.loads(path.read_text(encoding='utf-8'))[-1]
        if not record['ok']:raise AssertionError(case['name']+' has no successful call')
        result=record['result'];art={x['kind']:Path(x['path']) for x in result['artifacts']}
        if case['name'].startswith('bifa_'):
            size=256 if case['name']=='bifa_sysu' else 512
            with Image.open(art['mask_label']) as image:mask=np.asarray(image)
            assert mask.shape==(size,size) and mask.dtype==np.uint8 and np.isin(mask,[0,1]).all()
            assert int(mask.sum())==result['diagnostics']['changed_pixels']
        elif case['name']=='c2c':
            manifest=json.loads(Path(case['args']['analysis_manifest']).read_text(encoding='utf-8'))
            a=np.loadtxt(manifest['before']['path'],delimiter=',',skiprows=1);b=np.loadtxt(manifest['after']['path'],delimiter=',',skiprows=1)
            output=np.loadtxt(art['point_changes'],delimiter=',',skiprows=1);distance=np.linalg.norm(b[:,None]-a[None],axis=-1)
            np.testing.assert_array_equal(output[:,0],np.arange(len(b)));np.testing.assert_allclose(output[:,1:4],b);np.testing.assert_allclose(output[:,5],distance.min(1),atol=1e-10)
            np.testing.assert_array_equal(output[:,6],distance.min(1)>manifest['policy']['distance_threshold_m'])
        else:
            with rasterio.open(art['mask_label']) as ds:mask=ds.read(1);grid=(ds.crs,ds.transform,ds.width,ds.height);assert ds.nodata==255 and ds.dtypes==('uint8',)
            with rasterio.open(art['valid_mask']) as ds:valid=ds.read(1)==1;assert grid==(ds.crs,ds.transform,ds.width,ds.height)
            assert np.isin(mask,[0,1,255]).all() and np.array_equal(mask==255,~valid)
            manifest=json.loads(Path(case['args']['analysis_manifest']).read_text(encoding='utf-8'))
            source=manifest['observation']['path'] if case['name']=='prithvi_burn_real' else manifest['post_event']['path'] if case['name']=='floodvit' else manifest['before']['path']
            with rasterio.open(source) as ds:assert grid==(ds.crs,ds.transform,ds.width,ds.height)
            if case['name']=='worldfloods':
                water=[]
                for phase in ('before','after'):
                    with rasterio.open(art['water_probability_'+phase]) as ds:water.append(ds.read(1))
                threshold=manifest['policy']['water_probability_threshold'];np.testing.assert_array_equal(mask[valid],((water[0]<threshold)&(water[1]>=threshold))[valid])
        records.append({'case':case['name'],'passed':True,'scope':case['scope']})
    report={'passed':True,'checked_successful_cases':len(records),'cases':records,'accuracy_validation':False}
    (base/'artifacts-validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
