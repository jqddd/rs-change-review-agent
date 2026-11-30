"""Create an explicitly synthetic, georeferenced SAR processing fixture."""
from pathlib import Path
import json
import numpy as np
import rasterio
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[2]
def build_fixture(output_dir):
    OUT = Path(output_dir).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    profile = {'driver':'GTiff','height':80,'width':80,'count':1,'crs':'EPSG:32648',
               'transform':from_origin(500000, 2000000, 10, 10),'dtype':'float32','nodata':-9999.0}
    before=np.full((80,80),0.1,dtype=np.float32)
    after=before.copy()
    permanent=np.zeros_like(before,dtype=np.uint8)
    pre_water=permanent.copy()
    slope=np.ones_like(before)
    truth=np.zeros_like(permanent)
    truth[20:30,20:35]=1
    after[truth==1]=0.01
    permanent[10:18,10:18]=1
    before[permanent==1]=0.01;after[permanent==1]=0.001
    pre_water[40:45,30:40]=1
    before[pre_water==1]=0.01;after[pre_water==1]=0.002
    slope[50:58,15:22]=15;after[50:58,15:22]=0.01
    after[65,65]=0.01
    valid=np.ones_like(permanent);valid[:5,:5]=0
    before[valid==0]=-9999;after[valid==0]=-9999

    def write(name,values,dtype='float32',nodata=-9999.0):
     p=profile.copy();p.update(dtype=dtype,nodata=nodata)
     with rasterio.open(OUT/name,'w',**p) as dataset:dataset.write(values.astype(dtype),1)

    write('before_power.tif',before);write('after_power.tif',after)
    before_db=np.full_like(before,-9999);after_db=before_db.copy()
    before_db[valid==1]=10*np.log10(before[valid==1]);after_db[valid==1]=10*np.log10(after[valid==1])
    write('before_db.tif',before_db);write('after_db.tif',after_db)
    write('permanent_water.tif',permanent,'uint8',255)
    write('pre_event_water.tif',pre_water,'uint8',255)
    write('slope_degrees.tif',slope)
    write('valid_mask.tif',valid,'uint8',255)
    write('synthetic_expected_candidate.tif',truth,'uint8',255)
    policy={'schema_version':'0.1','profile_id':'t08-synthetic-logic-v1','calibration_status':'unvalidated_research',
     'method':'after_before_linear_power_ratio','ratio_threshold':0.4,'post_event_water_max_db':-16.0,
     'max_slope_degrees':3.0,'smoothing_radius_pixels':0,'smoothing_min_valid_fraction':0.8,
     'min_component_pixels':4,'connectivity':8,'max_pre_water_age_days':365}
    (OUT/'policy.json').write_text(json.dumps(policy,indent=2),encoding='utf-8')
    def sar(name,when,units):
     return {'path':str(OUT/name),'date':when,'sensor':'Sentinel-1','source_id':'synthetic-'+name,
       'instrument_mode':'IW','polarization':'VH','orbit_direction':'DESCENDING','relative_orbit':35,
       'units':units,'radiometric_calibrated':True,'terrain_corrected':True}
    manifest={'schema_version':'0.1','task_id':'T08','data_kind':'synthetic_fixture','event_date':'2020-06-10',
     'before':sar('before_db.tif','2020-06-01','sigma0_db'),'after':sar('after_db.tif','2020-06-13','sigma0_db'),
     'permanent_water':{'path':str(OUT/'permanent_water.tif'),'reference_end_date':'2019-12-31','source_id':'synthetic-permanent-water'},
     'pre_event_water':{'path':str(OUT/'pre_event_water.tif'),'reference_date':'2020-06-01','source_id':'synthetic-pre-event-water'},
     'slope':{'path':str(OUT/'slope_degrees.tif'),'units':'degree','source_id':'synthetic-slope'},
     'valid_mask':str(OUT/'valid_mask.tif'),'policy_profile':str(OUT/'policy.json')}
    (OUT/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    linear=json.loads(json.dumps(manifest));linear['before']=sar('before_power.tif','2020-06-01','sigma0_linear_power');linear['after']=sar('after_power.tif','2020-06-13','sigma0_linear_power')
    (OUT/'linear_manifest.json').write_text(json.dumps(linear,indent=2),encoding='utf-8')
    (OUT/'source.json').write_text(json.dumps({'kind':'synthetic_fixture','real_event_accuracy':False,
     'expected_retained_pixels':150,'grid':'synthetic UTM10m; not a real geographic observation',
     'purpose':'unit conversion, prior/permanent water, slope, component and NoData logic only',
     'policy_thresholds':'purpose-built for this synthetic numeric test; not calibrated on flood events'},indent=2),encoding='utf-8')
    return OUT


if __name__ == '__main__':
    print(build_fixture(ROOT / 'RS-Dataset/mcp-smoke/t08'))
