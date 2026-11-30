"""Prepare the official portable CloudCompare package locally; no system install."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path,PureWindowsPath
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
DIRECTORY=Path(__file__).resolve().parent
EXPECTED_MD5='55f90e46bd9565907e50b49a2f5f9490'
DOWNLOAD_URL='https://www.cloudcompare.org/release/CloudCompare_v2.13.2_bin_x64.7z'


def digest(path,algorithm='sha256'):
    with path.open('rb') as stream:return hashlib.file_digest(stream,algorithm).hexdigest()


def prepare(archive,destination):
    archive=Path(archive).resolve();destination=Path(destination).resolve()
    allowed=(ROOT/'work/t17-implementation').resolve()
    if not destination.is_relative_to(allowed):raise ValueError('Portable extraction destination must stay inside work/t17-implementation')
    if not archive.is_file() or digest(archive,'md5')!=EXPECTED_MD5:raise ValueError('Archive does not match the official 2.13.2 published MD5; no executable was run')
    seven=Path('C:/Program Files/7-Zip/7z.exe')
    if not seven.is_file():raise ValueError('7-Zip CLI missing; set up a trusted extractor separately')
    listing=subprocess.run([str(seven),'l','-slt',str(archive)],capture_output=True,text=True,check=True).stdout
    entries=listing.split('----------',1)[-1]
    for line in entries.splitlines():
        if line.startswith('Path = '):
            part=PureWindowsPath(line[7:])
            if part.is_absolute() or '..' in part.parts:raise ValueError('Unsafe archive member path')
    destination.mkdir(parents=True,exist_ok=True)
    subprocess.run([str(seven),'x','-y','-aos',str(archive),'-o'+str(destination)],capture_output=True,text=True,check=True)
    exes=list(destination.rglob('CloudCompare.exe'))
    if len(exes)!=1:raise ValueError('Expected exactly one CloudCompare.exe in portable package')
    exe=exes[0];plugins=list(exe.parent.glob('plugins/*M3C2*.dll'))
    if len(plugins)!=1:raise ValueError('Expected exactly one original M3C2 plugin')
    package={'version':'2.13.2','source':DOWNLOAD_URL,'official_md5':EXPECTED_MD5,'archive_sha256':digest(archive),
        'executable_relative':str(exe.relative_to(ROOT)).replace('\\','/'),'executable_sha256':digest(exe),
        'plugin_relative':str(plugins[0].relative_to(ROOT)).replace('\\','/'),'plugin_sha256':digest(plugins[0]),
        'license':'GPL-2.0-or-later; original archive and bundled licenses retained in local work directory',
        'system_install':False,'automatic_license_acceptance':False}
    (DIRECTORY/'runtime_package.json').write_text(json.dumps(package,indent=2)+'\n',encoding='utf-8')
    return package


def verify_native():
    from scripts.make_m3c2_fixture import create_fixture
    from algorithms.m3c2.inference import prepare_inputs,execute_native,parse_native,runtime_status
    import numpy as np
    from uuid import uuid4
    work=ROOT/'work/t17-implementation'/('bootstrap-'+uuid4().hex)
    work.mkdir(parents=True,exist_ok=False)
    manifest=create_fixture(work/'fixture');data=prepare_inputs(str(manifest));out=work/'output';out.mkdir()
    native,parameters,log,runtime,command=execute_native(data,out,allow_verified_package_bootstrap=True)
    columns,valid,labels,tolerance=parse_native(native,data)
    xyz=data['before'];x=xyz[:,0]-500000;y=xyz[:,1]-4200000
    up=(x>1.5)&(x<1.9)&(y>1.5)&(y<1.9)
    down=(x>3.1)&(x<3.3)&(y>.8)&(y<1.)
    stable=(x>.5)&(x<.9)&(y>2)&(y<2.4)
    missing=(x>3.7)&(y>3.7)
    assert valid[up].all() and valid[stable].all() and not valid[missing].any()
    assert np.allclose(columns['m3c2distance'][up],.3,atol=.005)
    assert (labels[up]==1).all() and (labels[stable]==0).all()
    # Negative patch is narrower; the projection cylinder can mix the boundary.
    assert np.median(columns['m3c2distance'][down])<-.15
    package=json.loads((DIRECTORY/'runtime_package.json').read_text())
    audit={**package,'verified_client_date':'2026-11-29','native_smoke_passed':True,
        'native_command':command,'bootstrap_native_output':str(native),'coordinate_tolerance_m':tolerance,
        'synthetic':{'reference_points':len(valid),'valid_points':int(valid.sum()),'invalid_points':int((~valid).sum()),
                     'significant_points':int((labels==1).sum()),'positive_distance_median_m':float(np.median(columns['m3c2distance'][up])),
                     'negative_distance_median_m':float(np.median(columns['m3c2distance'][down]))},
        'scope':'Known package plus actual original CLI/M3C2 on constructed surfaces; no real-scene accuracy or semantic/volume claim'}
    (DIRECTORY/'runtime_verified.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    return audit


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,default=ROOT/'work/t17-implementation/CloudCompare_v2.13.2_bin_x64.7z')
    parser.add_argument('--destination',type=Path,default=ROOT/'work/t17-implementation/CloudCompare')
    args=parser.parse_args()
    package=prepare(args.archive,args.destination)
    print(json.dumps(verify_native(),indent=2))
