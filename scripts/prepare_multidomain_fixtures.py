"""Explicit synthetic contract fixtures, plus an optional official real HLS example.

No synthetic image is presented as a real satellite observation or accuracy set.
Run in mcp_services/multidomain's environment before validate_multidomain_tools.py.
"""
import argparse,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import h5py
import numpy as np
import rasterio
from rasterio.transform import from_origin
from PIL import Image,ImageDraw

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--hls-example',type=Path);args=parser.parse_args()
    out=ROOT/'RS-Dataset/mcp-smoke/multidomain';out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(20261205);source={'kind':'synthetic_contract_fixture','not_accuracy_data':True}
    def dump(name,value):
        path=out/(name+'.json');path.write_text(json.dumps({'schema_version':'0.1','source':source,**value},indent=2));return str(path)
    def tif(name,values,nodata=None,transform=None,crs='EPSG:32650'):
        values=np.asarray(values);values=values[None] if values.ndim==2 else values
        p=out/(name+'.tif')
        with rasterio.open(p,'w',driver='GTiff',width=values.shape[-1],height=values.shape[-2],count=len(values),dtype=values.dtype,crs=crs,transform=transform or from_origin(500000,3500000,10,10),nodata=nodata) as ds:ds.write(values)
        return str(p)
    for s in (256,512):
        a=Image.fromarray(rng.integers(60,150,(s,s,3),dtype=np.uint8));b=a.copy();ImageDraw.Draw(b).rectangle((s//3,s//3,2*s//3,2*s//3),fill=(200,190,180))
        a.save(out/f'rgb_before_{s}.png');b.save(out/f'rgb_after_{s}.png')
    cases=[]
    for name,s in [('sysu',256),('dsifn',512),('clcd',512)]:cases.append({'name':'bifa_'+name,'tool':'rs_bifa_'+name+'_detect_changes','service':'multidomain','args':{'image_before':str(out/f'rgb_before_{s}.png'),'image_after':str(out/f'rgb_after_{s}.png')},'scope':'synthetic RGB contract input, not target-domain accuracy'})
    shape=(128,128);valid=np.ones(shape,np.uint8);valid[:3]=0;qa=tif('optical_valid',valid)
    base=rng.uniform(.08,.3,(4,*shape)).astype(np.float32);after=base.copy();after[:,40:80,40:80]=np.array([.1,.1,.06,.02])[:,None,None]
    observations={phase:{'date':day,'sensor':'Sentinel-2','processing_level':'L1C','unit':'toa_reflectance','band_ids':['B02','B03','B04','B08'],'path':tif('water_'+phase,a),'bands':[1,2,3,4],'scale':1,'offset':0,'valid_mask':qa} for phase,day,a in [('before','2020-01-01',base),('after','2020-01-10',after)]}
    water=dump('worldfloods',{'task':'worldfloods_water_pair','aligned':True,**observations,'policy':{'calibration_status':'experimental','water_probability_threshold':.5,'cloud_probability_threshold':.5}})
    cases.append({'name':'worldfloods','tool':'rs_worldfloods_compare_optical_water','service':'multidomain','args':{'analysis_manifest':water},'scope':'synthetic calibrated-range data, not actual Sentinel-2 or flood accuracy'})
    observations={};qa224=tif('sar_valid',np.ones((224,224),np.uint8))
    for phase,day in [('pre_event_1','2020-01-02'),('pre_event_2','2020-01-01'),('post_event','2020-01-10')]:
        a=rng.uniform(.01,.12,(2,224,224)).astype(np.float32)
        if phase=='post_event':a[:,70:150,70:150]*=.1
        observations[phase]={'date':day,'sensor':'Sentinel-1','product':'GRD','unit':'sigma0_linear_power','preprocessing_profile':'kuro_siwo_grd','band_ids':['VV','VH'],'path':tif(phase,a),'bands':[1,2],'valid_mask':qa224,'orbit_direction':'ascending','relative_orbit':1,'geometry_id':'synthetic_common_grid'}
    sar=dump('floodvit',{'task':'floodvit_sar','aligned':True,**observations})
    cases.append({'name':'floodvit','tool':'rs_floodvit_detect_sar_floods','service':'multidomain','args':{'analysis_manifest':sar},'scope':'synthetic SAR-like numbers, not acquired SAR or flood accuracy'})
    rgb=rng.integers(60,150,(3,1024,1024),dtype=np.uint8);sar=rng.integers(0,200,(1,1024,1024),dtype=np.uint8);qa1024=tif('bright_valid',np.ones((1024,1024),np.uint8))
    bright=dump('bright',{'task':'changemamba_bright','aligned':True,'radiometric_profile':'BRIGHT_published_uint8',
        'before':{'date':'2020-01-01','modality':'optical','unit':'BRIGHT_published_uint8','path':tif('bright_before',rgb),'valid_mask':qa1024},
        'after':{'date':'2020-01-02','modality':'SAR','unit':'BRIGHT_published_uint8','path':tif('bright_after',sar),'valid_mask':qa1024}})
    cases.append({'name':'bright','tool':'rs_changemamba_bright_assess_damage','service':'multidomain','args':{'analysis_manifest':bright},'expected_error':'Checkpoint incompatible','scope':'strict rejection of incompatible official checkpoint; NOT successful inference'})
    irmad_before=rng.uniform(.05,.5,(4,64,64));irmad_after=irmad_before+rng.normal(0,.003,irmad_before.shape);irmad_after[:,20:35,20:35]+=.2
    qa64=tif('irmad_valid',np.ones((64,64),np.uint8));obs={}
    for phase,day,a in [('before','2020-01-01',irmad_before),('after','2020-02-01',irmad_after)]:obs[phase]={'date':day,'sensor':'synthetic_optical','modality':'optical','unit':'surface_reflectance','path':tif('irmad_'+phase,a.astype(np.float32)),'bands':[1,2,3,4],'band_ids':['blue','green','red','nir'],'scale':1,'offset':0,'valid_mask':qa64}
    im=dump('irmad',{'task':'irmad','aligned':True,**obs,'policy':{'calibration_status':'experimental','change_tail_threshold':.01,'max_iterations':50,'tolerance':1e-4}})
    cases.append({'name':'irmad','tool':'rs_irmad_detect_spectral_changes','service':'multidomain','args':{'analysis_manifest':im},'scope':'synthetic planted spectral change; numerical/contract check'})
    a=rng.uniform(0,10,(200,3));b=a.copy();b[:30,2]+=2
    frame={'type':'local_cartesian','id':'synthetic_fixture','unit':'metre','vertical_reference':'synthetic_plane'};obs={}
    for phase,day,cloud in [('before','2020-01-01',a),('after','2020-01-02',b)]:
        path=out/(phase+'_points.csv');np.savetxt(path,cloud,delimiter=',',header='x,y,z',comments='');obs[phase]={'date':day,'format':'xyz_csv','path':str(path),'coordinate_system':frame}
    cm=dump('c2c',{'task':'pointcloud_c2c','aligned':True,'common_coverage_verified':True,'registration_error_m':.01,**obs,'policy':{'calibration_status':'experimental','distance_threshold_m':.3}})
    cases.append({'name':'c2c','tool':'rs_c2c_compare_pointclouds','service':'multidomain','args':{'analysis_manifest':cm},'scope':'synthetic analytic point clouds; exact-neighbour check'})
    from algorithms.landslide4sense.inference import BANDS
    path=out/'landslide_prepared.h5'
    with h5py.File(path,'w') as f:f['img']=rng.normal(0,1,(128,128,14)).astype(np.float32)
    landslide=dump('landslide4sense',{'task':'landslide4sense','data_profile':'official_landslide4sense_h5','band_ids':BANDS,'image_path':str(path)})
    cases.append({'name':'landslide4sense_missing_checkpoint','tool':'rs_landslide4sense_segment_landslides','service':'multidomain','args':{'analysis_manifest':landslide},'expected_error':'checkpoint unavailable locally','scope':'explicit missing-weight rejection, NOT successful inference'})
    if args.hls_example:
        src=args.hls_example.resolve();dst=out/'official_hls_example.tif';shutil.copyfile(src,dst)
        with rasterio.open(src) as ds:
            arr=ds.read(masked=True);valid=(~np.ma.getmaskarray(arr)).all(0).astype(np.uint8);tr=ds.transform;crs=ds.crs
        qa=tif('hls_valid',valid,transform=tr,crs=crs)
        pr=dump('prithvi_burn_real',{'task':'prithvi_burn_scars','source':{'kind':'real_author_public_example','not_independent_accuracy_data':True,'url':'https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars/blob/a3f2c410e45b8ac7417976614528a872f024d831/examples/subsetted_512x512_HLS.S30.T10SEH.2018190.v1.4_merged.tif'},'observation':{'date':'2018-07-09','sensor':'HLS.S30','unit':'surface_reflectance','processing_profile':'HLS_BurnScars','path':str(dst),'bands':[1,2,3,4,5,6],'band_ids':['BLUE','GREEN','RED','NIR_NARROW','SWIR_1','SWIR_2'],'scale':1,'offset':0,'valid_mask':qa}})
        cases.append({'name':'prithvi_burn_real','tool':'rs_prithvi_segment_burn_scars','service':'prithvi_burn','device':'cpu','args':{'analysis_manifest':pr},'scope':'real author HLS example, no independent GT; source NoData only, cloud QA not independently checked'})
    (out/'cases.json').write_text(json.dumps(cases,indent=2));print(f'Wrote {len(cases)} explicitly scoped cases to {out}')
if __name__=='__main__':main()
