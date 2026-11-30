"""Synthetic aligned point surfaces for native M3C2 plumbing, no real3D event GT."""
from pathlib import Path
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def create_fixture(directory):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    x,y=np.meshgrid(np.arange(41)*.1,np.arange(41)*.1)
    z=.002*np.sin(x*3)*np.cos(y*2)
    before=np.column_stack([500000+x.ravel(),4200000+y.ravel(),100+z.ravel()])
    after=before.copy();up=(x.ravel()>=1.1)&(x.ravel()<=2.3)&(y.ravel()>=1.1)&(y.ravel()<=2.3)
    down=(x.ravel()>=2.9)&(x.ravel()<=3.5)&(y.ravel()>=.6)&(y.ravel()<=1.2)
    after[up,2]+=.3;after[down,2]-=.2
    after=after[~((x.ravel()>3.1)&(y.ravel()>3.1))]
    for name,values in [('before',before),('after',after)]:np.savetxt(directory/(name+'.csv'),values,delimiter=',',header='x,y,z',comments='',fmt='%.10f')
    frame={'type':'projected','id':'EPSG:32650','unit':'metre','vertical_reference':'synthetic common datum, not surveyed'}
    manifest={'schema_version':'0.1','task':'pointcloud_m3c2',
        'before':{'path':'before.csv','format':'xyz_csv','date':'2023-01-01','coordinate_system':frame},
        'after':{'path':'after.csv','format':'xyz_csv','date':'2023-07-01','coordinate_system':frame},
        'registration':{'aligned':True,'error_m':.01,'error_source':'synthetic common coordinates; explicit conservative toy error, not measured registration'},
        'policy_path':'policy.json','source':{'kind':'synthetic','real_scene':False,'ground_truth':None,'description':'41x41 plane with constructed local up0.3m/down0.2m and missing-after patch; no real structure labels or scene accuracy.'}}
    policy=json.loads((ROOT/'configs/policies/m3c2_research_v1.json').read_text())
    (directory/'policy.json').write_text(json.dumps(policy,indent=2)+'\n',encoding='utf-8')
    path=directory/'analysis_manifest.json';path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    return path


if __name__=='__main__':print(create_fixture(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'RS-Dataset/mcp-smoke/t17'))
