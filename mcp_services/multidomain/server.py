"""Additional domain candidates, each with fixed task weights and explicit inputs.

One process/environment serves related candidates. Models are loaded only when
called; task algorithms remain independently callable without MCP.
"""
from contextlib import redirect_stdout
from functools import partial
import json,os
from pathlib import Path
import sys
import threading
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
# On Windows, loading SciPy's Fortran extensions after stdio worker threads
# start can hang in extension initialization. Initialize math libraries on the
# main thread before MCP starts; this does not load any model or checkpoint.
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key,os.environ.get('RS_NUM_THREADS','4'))
with redirect_stdout(sys.stderr):
    import scipy.stats
    import scipy.spatial
if os.environ.get('RS_MCP_DEBUG_STACK_SECONDS'):
    import faulthandler
    faulthandler.dump_traceback_later(int(os.environ['RS_MCP_DEBUG_STACK_SECONDS']),repeat=True,file=sys.stderr)
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field
from mcp_services.common import InferenceService,InferenceResult

mcp=FastMCP('rs_multidomain_candidates',instructions='Offline additional domain-specific research candidates. Check each tool capability and manifest requirements. No training, downloads, automatic image resizing, arbitrary code or model-bestness claims. Unavailable checkpoints must be reported, never replaced with random weights.')
_lock=threading.RLock()
PROFILES={}

def profile_resource(name,profile):
    def read()->str:return json.dumps(profile,ensure_ascii=False)
    mcp.resource('rs://capabilities/'+name)(read)

def bifa_backend(profile,weight_path,device):
    from algorithms.bifa.inference import BiFADetector
    return BiFADetector(weight_path,device,profile)

def register_bifa(name,dataset,size,task):
    weight=ROOT/'RS-Weight/bifa'/(name.upper()+'.pth');tool='rs_bifa_'+name+'_detect_changes'
    profile={'schema_version':'0.1','algorithm':'BiFA mit_b0','tool_name':tool,'task':task,'training_dataset':dataset,'input_modality':'RGB optical','input_size':[size,size],'automatic_resize':False,'requires_model_weights':True,'weights_present':weight.is_file(),'supported_devices':['cpu','cuda:0'],'reports_semantic_destination':False,'independent_domain_accuracy_validated':False,'original_paper_metrics_reproduced':False}
    service=InferenceService(algorithm='BiFA_'+name,task=task,weight_path=weight,backend_factory=partial(bifa_backend,name),input_size=(size,size),training_dataset=dataset,capability_overrides={'warnings':['Binary task-specific candidates; dataset match alone does not guarantee local or cross-domain accuracy.']})
    def detect(image_before:str=Field(description=f'Absolute aligned before RGB PNG/JPEG, native{size}x{size}; no resize.'),image_after:str=Field(description=f'Absolute aligned after RGB PNG/JPEG, native{size}x{size}.'),output_dir:str=Field(description='Absolute output directory; unique child created.'))->InferenceResult:
        with _lock,redirect_stdout(sys.stderr):return service.run(image_before,image_after,output_dir)
    detect.__doc__=f'Run official BiFA {dataset} weights for {task}, native RGB{size}x{size}. Binary candidates only; no semantic destination, alignment check, calibrated confidence or accuracy guarantee.'
    mcp.tool(name=tool,annotations=ToolAnnotations(title=f'BiFA {dataset} changes',readOnlyHint=False,destructiveHint=False,idempotentHint=False,openWorldHint=False))(detect)
    PROFILES[tool]=profile;profile_resource('bifa_'+name,profile)

register_bifa('sysu','SYSU-CD',256,'mixed_landcover_change')
register_bifa('dsifn','DSIFN-CD',512,'mixed_landcover_change')
register_bifa('clcd','CLCD',512,'cropland_change')

def register_manifest(name,tool,module,description,contract,profile):
    def run(analysis_manifest:str=Field(description=contract),output_dir:str=Field(description='Absolute local output directory; unique child created.'))->InferenceResult:
        try:
            with _lock,redirect_stdout(sys.stderr):
                import importlib
                algorithm=importlib.import_module(module)
                return InferenceResult(**algorithm.run_manifest(analysis_manifest,output_dir))
        except Exception as exc:raise ToolError(f'{name}: {type(exc).__name__}: {exc}') from exc
    run.__doc__=description
    mcp.tool(name=tool,annotations=ToolAnnotations(title=name,readOnlyHint=False,destructiveHint=False,idempotentHint=False,openWorldHint=False))(run)
    profile={'schema_version':'0.1','tool_name':tool,'algorithm':name,'input_kind':'absolute_local_json_manifest','training_tool_exposed':False,'online_data_access':False,'automatic_registration_or_resampling':False,'independent_domain_accuracy_validated':False,**profile}
    PROFILES[tool]=profile;profile_resource(name,profile)

register_manifest('worldfloods','rs_worldfloods_compare_optical_water','algorithms.worldfloods.inference',
    'Compare two dated Sentinel-2 L1C B02/B03/B04/B08 physical-reflectance GeoTIFFs using WorldFloodsV2 UNet. Predict cloud/water per date and newly-water candidates in joint clear/valid pixels. New water is not verified flood attribution.',
    'Absolute schema0.1 task=worldfloods_water_pair JSON; aligned=true; dated before/after Sentinel-2 L1C toa_reflectance path/bands/band_ids=[B02,B03,B04,B08]/scale/offset/valid_mask. Native H,W64..512 divisible8. Experimental policy water_probability_threshold and cloud_probability_threshold.',
    {'task_id':'T08','task':'optical_new_water_candidates','training_dataset':'WorldFloodsV2','input_bands':['B02','B03','B04','B08'],'requires_model_weights':True,'weights_present':(ROOT/'RS-Weight/worldfloods/model.pt').is_file(),'supported_devices':['cpu','cuda:0'],'requires_dates':2,'reports_verified_flood_cause':False,'license':'weights/data CC-BY-NC-4.0; code LGPL-3.0'})
register_manifest('floodvit','rs_floodvit_detect_sar_floods','algorithms.floodvit.inference',
    'Run official FloodViT KuroSiwo GRD weights on three dated native224x224 Sentinel-1 VV/VH sigma0 linear-power patches. Return no-water/permanent-water/flood candidates. Requires TWO pre-event images and one post-event image, not a two-date RGB pair.',
    'Absolute schema0.1 task=floodvit_sar JSON; aligned=true; pre_event_1/pre_event_2/post_event each date,sensor=Sentinel-1,product=GRD,unit=sigma0_linear_power,preprocessing_profile=kuro_siwo_grd,band_ids=[VV,VH],path,bands,valid_mask,orbit_direction,relative_orbit,geometry_id. No SLC/dB input.',
    {'task_id':'T08','task':'SAR_flood_candidates','training_dataset':'KuroSiwo RandomEvents','input_modality':'Sentinel-1 GRD VV/VH linear power','requires_dates':3,'native_size':[224,224],'requires_model_weights':True,'weights_present':(ROOT/'RS-Weight/floodvit/floodvit_state_dict.pt').is_file(),'supported_devices':['cpu','cuda:0'],'checkpoint_specific_normalization':{'clamp':[0,.15],'mean':[.0953,.0264],'std':[.0427,.0215]}})
register_manifest('changemamba_bright','rs_changemamba_bright_assess_damage','algorithms.changemamba_bright.inference',
    'Currently unavailable: official BRIGHT checkpoint and published building-decoder stage1 are structurally incompatible; strict loading refuses inference. Reserved contract for paired optical RGB BEFORE and grayscale SAR AFTER in published BRIGHT uint8 radiometry, native1024x1024. Do not select as an operational detector.',
    'Absolute schema0.1 task=changemamba_bright JSON; aligned=true; radiometric_profile=BRIGHT_published_uint8; before/after date,path,valid_mask,unit=BRIGHT_published_uint8 and modality optical/SAR respectively. GeoTIFF same grid. Before3bands uint8; after1band uint8.',
    {'task_id':'T11','task':'multimodal_building_damage','training_dataset':'BRIGHT standard ML split','input_modality':['optical','SAR'],'native_size':[1024,1024],'requires_model_weights':True,'weights_present':(ROOT/'RS-Weight/changemamba_bright/ckpt_ChangeMamba_bright_standard_ML_split.pth').is_file(),'operational_status':'blocked_checkpoint_graph_mismatch','available_for_inference':False,'supported_devices':['cpu','cuda:0'],'reports_instance_damage':False})
landslide_weight = ROOT / 'RS-Weight/landslide4sense/batch3500_F1_7396.pth'
landslide_ready = landslide_weight.is_file() and (ROOT / 'algorithms/landslide4sense/checkpoint.json').is_file()
register_manifest('landslide4sense','rs_landslide4sense_segment_landslides','algorithms.landslide4sense.inference',
    'Single-date Landslide4Sense official 14-channel U-Net segmentation on benchmark-prepared HDF5 128x128 patches. Requires the audited official checkpoint. Does not identify new landslides.',
    'Absolute schema0.1 task=landslide4sense JSON; data_profile=official_landslide4sense_h5; image_path refers to HDF5 img128x128x14; band_ids=[B1,B2,B3,B4,B5,B6,B7,B8,B9,B10,B11,B12,ALOS_slope,ALOS_DEM]. Raw S2/terrain cannot substitute for benchmark preprocessing.',
    {'task_id':'T10','task':'single_date_landslide_segmentation','training_dataset':'Landslide4Sense2022','requires_model_weights':True,'weights_present':landslide_weight.is_file(),'operational_status':'checkpoint_ready_to_validate' if landslide_ready else 'blocked_missing_official_checkpoint','available_for_inference':landslide_ready,'download_url':'https://cloud.iarai.ac.at/index.php/s/CgbjDRK6B5KYaLE','supported_devices':['cpu','cuda:0'],'georeferencing':None,'reports_new_landslides':False})
register_manifest('irmad','rs_irmad_detect_spectral_changes','algorithms.irmad.inference',
    'Compute IR-MAD iteratively reweighted canonical-variate spectral-change candidates on same-sensor optical reflectance GeoTIFFs with2..32 matched bands. Untrained CPU baseline, not semantic land-cover classes or calibrated confidence.',
    'Absolute schema0.1 task=irmad JSON; aligned=true; dated before/after optical sensor/unit(surface_reflectance or toa_reflectance)/path/bands/band_ids/scale/offset/valid_mask. Matching sensors, ordered bands, units, grids. Experimental policy change_tail_threshold,max_iterations,tolerance.',
    {'task_ids':['T03','T06','T15'],'task':'class_agnostic_spectral_change','requires_model_weights':False,'supported_devices':['cpu'],'reports_semantics':False,'calibrated_confidence':False})
register_manifest('c2c','rs_c2c_compare_pointclouds','algorithms.c2c.inference',
    'Compute exact unsigned directed AFTER-to-BEFORE nearest-neighbour point-cloud distances and threshold candidates in metres. Cheap C2C contrast to M3C2; not signed motion, significance, volume, or damage classes.',
    'Absolute schema0.1 task=pointcloud_c2c JSON; dated before/after format=xyz_csv,path,matching coordinate_system(type projected/local_cartesian,id,unit=metre,vertical_reference). Exact x,y,z CSV header; aligned=true,common_coverage_verified=true,registration_error_m. Experimental policy distance_threshold_m exceeding registration error.',
    {'task_id':'T17','task':'unsigned_pointcloud_geometric_change','requires_model_weights':False,'supported_devices':['cpu'],'direction':'after_to_before','reports_semantics':False,'reports_volume':False,'reports_statistical_significance':False})

if __name__=='__main__':mcp.run(transport='stdio')
