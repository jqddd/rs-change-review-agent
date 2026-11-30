"""Create explicit synthetic dense COLD history plus adapted public-author point demo."""
from datetime import date
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
BANDS=['blue','green','red','nir','swir1','swir2']


def create_fixture(directory,scenario='disturbance'):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    dates=np.arange(date(2000,1,1).toordinal(),date(2020,12,31).toordinal(),16,dtype=np.int64)
    rng=np.random.default_rng(23)
    base=np.array([1300,1800,1500,5200,2800,2100]);amplitude=np.array([40,55,40,130,75,60])
    values=base+np.sin(2*np.pi*dates[:,None]/365.25)*amplitude+rng.normal(0,5,(len(dates),6))
    if scenario not in {'stable','disturbance','recovery'}:raise ValueError('Unknown controlled scenario')
    if scenario in {'disturbance','recovery'}:
        shift=np.array([300,250,500,-2200,700,900])
        values[dates>=date(2010,1,1).toordinal()]+=shift
        if scenario=='recovery':values[dates>=date(2015,1,1).toordinal()]-=shift*.8
    values=np.rint(values).astype(np.int64);qa=np.zeros(len(dates),dtype=np.int64)
    qa[::29]=4  # explicitly cloudy observations remain present and flagged
    series=directory/'series.npz';np.savez_compressed(series,dates=dates,values=values,qa=qa)
    policy=json.loads((ROOT/'configs/policies/cold_research_v1.json').read_text())
    policy_path=directory/'policy.json';policy_path.write_text(json.dumps(policy,indent=2)+'\n',encoding='utf-8')
    manifest={'schema_version':'0.1','task':'historical_cold',
        'identity':{'pixel_id':'synthetic-point-'+scenario,'sensor':'constructed optical six-band sequence',
            'processing_level':'synthetic_scaled_reflectance','bands':BANDS,'units':'reflectance_scaled_10000',
            'spatial_reference':{'type':'unreferenced_point','source_id':'synthetic-cold-controlled-'+scenario}},
        'series_path':'series.npz','policy_path':'policy.json','policy_sha256':hashlib.sha256(policy_path.read_bytes()).hexdigest(),
        'as_of':date.fromordinal(int(dates[-1])).isoformat(),
        'source':{'kind':'synthetic','real_event':False,'scenario':scenario,
            'description':'Constructed seasonal optical point sequence. Large sustained step(s) check native sensitivity, not real-event precision or calibrated recovery.'}}
    path=directory/'analysis_manifest.json';path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    return path


def prepare_public_author_demo(directory):
    """Reuse already source-audited T07 inputs, joining history and update chronologically."""
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    source_root=ROOT/'RS-Dataset/mcp-smoke/t07'
    a=json.loads((source_root/'manifest.json').read_text());b=json.loads((source_root/'update_manifest.json').read_text())
    if a['identity']!=b['identity']:raise ValueError('Public demo identity mismatch')
    values={}
    for key in ('dates','values','qa'):
        with np.load(source_root/'initialize_series.npz',allow_pickle=False) as first,np.load(source_root/'update_series.npz',allow_pickle=False) as second:
            values[key]=np.concatenate([first[key],second[key]])
    np.savez_compressed(directory/'series.npz',**values)
    policy=json.loads((ROOT/'configs/policies/cold_research_v1.json').read_text())
    (directory/'policy.json').write_text(json.dumps(policy,indent=2)+'\n',encoding='utf-8')
    manifest={'schema_version':'0.1','task':'historical_cold','identity':a['identity'],'series_path':'series.npz','policy_path':'policy.json',
        'policy_sha256':hashlib.sha256((directory/'policy.json').read_bytes()).hexdigest(),'as_of':b['as_of'],
        'source':{'kind':'author_public_real_point','ground_truth':None,'source_preparation':a['source_preparation'],
            'description':'502 original author agricultural observations adapted to six-band COLD. Processing level unverified; not a forest-event benchmark or exact original tutorial protocol.'}}
    path=directory/'analysis_manifest.json';path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    return path


if __name__=='__main__':
    target=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'RS-Dataset/mcp-smoke/t16'
    print(create_fixture(target))
    print(create_fixture(target/'stable','stable'))
    print(create_fixture(target/'recovery','recovery'))
    if (ROOT/'RS-Dataset/mcp-smoke/t07/manifest.json').is_file():print(prepare_public_author_demo(target/'author_public'))
