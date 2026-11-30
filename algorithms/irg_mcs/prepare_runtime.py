"""Fetch only the pinned official graph-cut package into ignored local storage.

Run explicitly as a local CLI. MCP inference never downloads packages.
The included MIT wrapper and GPL maxflow notices are preserved without changes.
"""
from pathlib import Path
import hashlib
import io
import json
import urllib.request
import zipfile

ROOT=Path(__file__).resolve().parents[2]
URL='https://raw.githubusercontent.com/yulisun/IRG-McS/eec2afce73d9da749034354b7522c69c82c0404a/GC.zip'
ZIP_SHA256='00c55cf8db8b3abcd3c8fc5b62f2609e7457733f597c969e7b81d35502f99664'
MEX_SHA256='691b1a21cf1ebf5ff9c6175674dc8965d4cfae8ec0a376b95ae24eba22984d01'

def prepare():
    directory=(ROOT/'work/t13-implementation/GC').resolve();directory.mkdir(parents=True,exist_ok=True)
    archive=ROOT/'work/t13-implementation/GC.zip'
    if archive.is_file():payload=archive.read_bytes()
    else:
        with urllib.request.urlopen(URL,timeout=60) as response:payload=response.read(2_000_000)
    if hashlib.sha256(payload).hexdigest()!=ZIP_SHA256:raise ValueError('Official GC.zip SHA256 mismatch')
    with zipfile.ZipFile(io.BytesIO(payload)) as zipped:
        if zipped.testzip() is not None:raise ValueError('Graph-cut archive CRC failed')
        for member in zipped.infolist():
            if member.is_dir():continue
            target=(directory/member.filename).resolve()
            if not target.is_relative_to(directory):raise ValueError('Archive member escaped local graph-cut directory')
            data=zipped.read(member)
            if target.exists() and target.read_bytes()!=data:raise ValueError(f'Existing file differs; not overwritten: {target}')
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():target.write_bytes(data)
    mex=directory/'GC/graphCutMex.mexw64'
    if hashlib.sha256(mex.read_bytes()).hexdigest()!=MEX_SHA256:raise ValueError('Pinned MEX SHA256 mismatch')
    return {'prepared':True,'graphcut_dir':str(mex.parent),'graphcut_sha256':MEX_SHA256,
            'matlab_license_tested':False,'native_algorithm_tested':False,
            'licenses':['wrapper MIT','maxflow-v3.03 GPL, see bundled GPL.TXT and README.TXT']}

if __name__=='__main__':print(json.dumps(prepare(),ensure_ascii=False,indent=2))
