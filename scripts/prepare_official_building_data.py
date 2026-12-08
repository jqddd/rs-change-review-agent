"""Verify the author's original LEVIR-CD test ZIP and freeze lossless test windows."""
import argparse
import hashlib
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image
import requests
from evaluation.core import read_json,sha256_file,write_json

URL='https://drive.usercontent.google.com/download?id=1jj3qJD_grJlgIhUWO09zibRGJe0R4Tn0&export=download&confirm=t&stage=official-baseline-v1'
SIZE=496305323
MD5='07d5dd89e46f5c1359e2eca746989ed9'


def download(destination):
    if destination.exists():return
    partial=destination.with_suffix('.zip.partial')
    offset=partial.stat().st_size if partial.exists() else 0
    with requests.get(URL,headers={'Range':f'bytes={offset}-{SIZE-1}'},timeout=(15,90),stream=True) as response:
        response.raise_for_status()
        if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {offset}-{SIZE-1}/{SIZE}':
            raise ValueError('Expected exact original test archive byte range')
        with partial.open('ab' if offset else 'wb') as stream:
            for block in response.iter_content(2**20):
                stream.write(block)
    if partial.stat().st_size!=SIZE:raise ValueError('Incomplete test archive; resume this command')
    partial.rename(destination)


def prepare():
    root=ROOT/'RS-Dataset/LEVIR-CD';root.mkdir(parents=True,exist_ok=True)
    archive=root/'test.zip';download(archive)
    md5=hashlib.md5()
    with archive.open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):md5.update(block)
    if archive.stat().st_size!=SIZE or md5.hexdigest()!=MD5:
        raise ValueError('Official LEVIR-CD archive checksum differs')
    out=root/'official-test';out.mkdir(exist_ok=True)
    window_root=root/'official-test-256';window_root.mkdir(exist_ok=True)
    with ZipFile(archive) as file:
        groups={}
        for info in file.infolist():
            parts=Path(info.filename).parts
            if len(parts)>=2 and parts[-2] in ('A','B','label') and parts[-1].endswith('.png'):
                groups.setdefault(parts[-1],{})[parts[-2]]=info
        if len(groups)!=128 or any(set(g)!=set(('A','B','label')) for g in groups.values()):
            raise ValueError('Expected 128 complete official LEVIR-CD test parents')
        parents=[];windows=[]
        for name,fields in sorted(groups.items()):
            paths={};crcs={}
            for folder,phase in [('A','before'),('B','after'),('label','label')]:
                path=out/f'{Path(name).stem}-{phase}.png'
                raw=file.read(fields[folder])
                if not path.exists():path.write_bytes(raw)
                if path.read_bytes()!=raw:raise ValueError('Existing test image differs from archive')
                with Image.open(path) as image:
                    if image.size!=(1024,1024) or (phase!='label' and image.mode!='RGB'):
                        raise ValueError('Unexpected original LEVIR-CD image grid')
                    if phase=='label' and (np.asarray(image).ndim!=2 or np.asarray(image).dtype!=np.uint8):
                        raise ValueError('Official label taxonomy changed')
                paths[phase]=str(path);crcs[phase]=f'{fields[folder].CRC:08x}'
            with Image.open(paths['label']) as image:
                codes,freq=np.unique(np.asarray(image),return_counts=True)
            parent={'dataset_id':'levir','id':Path(name).stem,'source_group':name,'role':'evaluation','foreground':255,
                    'files':paths,'sha256':{k:sha256_file(v) for k,v in paths.items()},'archive_crc32':crcs,
                    'original_label_counts':{str(int(k)):int(v) for k,v in zip(codes,freq)}}
            parents.append(parent)
            for y in range(0,1024,256):
                for x in range(0,1024,256):
                    identifier=f'{Path(name).stem}-x{x}-y{y}';files={}
                    for phase,path in paths.items():
                        target=window_root/f'{identifier}-{phase}.png'
                        with Image.open(path) as image:image.crop((x,y,x+256,y+256)).save(target)
                        files[phase]=str(target)
                    windows.append({'dataset_id':'levir','id':identifier,'source_group':name,'role':'evaluation',
                        'foreground':255,'files':files,'sha256':{k:sha256_file(v) for k,v in files.items()},'crop_box':[x,y,x+256,y+256]})
        source={'author_homepage':'https://justchenhao.github.io/LEVIR/',
                'author_google_drive_folder':'https://drive.google.com/drive/folders/1dLuzldMRmbBNKPpUkX8Z53hi6NHLrWim',
                'google_file_id':'1jj3qJD_grJlgIhUWO09zibRGJe0R4Tn0','archive':str(archive),
                'archive_bytes':SIZE,'md5':MD5,'sha256':sha256_file(archive),
                'checksum_reference':'https://docs.torchgeo.org/en/v0.6.0/_modules/torchgeo/datasets/levircd.html',
                'split':'author test partition; checkpoint-selection independence must be assessed separately'}
        write_json(root/'official-test-manifest.json',{'source':source,'native_size':1024,'sample_count':128,'samples':parents})
        write_json(root/'official-test-256-manifest.json',{'source':source,'native_size':256,'sample_count':2048,'source_parent_count':128,
                   'protocol':'all 16 nonoverlapping lossless 256 windows from every official test parent; no resizing','samples':windows})
    print(root/'official-test-256-manifest.json',flush=True)

if __name__=='__main__':prepare()
