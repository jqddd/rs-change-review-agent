"""Local manifest/output helpers shared by the additional task candidates.

No inference, registration, band selection or radiometric conversion is implicit.
"""
from datetime import date
import hashlib
import json
from pathlib import Path
import time
from uuid import uuid4
import numpy as np
import rasterio

NODATA=-9999.0

def absolute(value, field):
    if not isinstance(value,str) or not value.strip() or not Path(value).is_absolute():
        raise ValueError(f'{field} must be an absolute local path')
    return Path(value).resolve()

def local_file(value,base):
    if not isinstance(value,str) or not value.strip():raise ValueError('Missing local file reference')
    path=Path(value);path=(path if path.is_absolute() else base/path).resolve()
    if not path.is_file():raise ValueError(f'Input file not found: {path}')
    return path

def read_json(path):
    if path.stat().st_size>2_000_000:raise ValueError('JSON exceeds 2MB')
    obj=json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(obj,dict):raise ValueError('Expected JSON object')
    return obj

def manifest(value,task):
    p=absolute(value,'analysis_manifest');obj=read_json(p)
    if obj.get('schema_version')!='0.1' or obj.get('task')!=task:raise ValueError(f'Expected schema_version=0.1 task={task}')
    return p,obj

def finite(value,field,low=None,high=None):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value):raise ValueError(f'{field} must be a finite number')
    if low is not None and value<low or high is not None and value>high:raise ValueError(f'{field} out of bounds')
    return float(value)

def integer(value,field,low,high):
    if isinstance(value,bool) or not isinstance(value,int) or not low<=value<=high:raise ValueError(f'{field} must be integer {low}..{high}')
    return value

def dated_pair(m):
    try:dates=[date.fromisoformat(m[x]['date']) for x in ('before','after')]
    except (KeyError,ValueError,TypeError) as exc:raise ValueError('Explicit ISO dates required') from exc
    if not dates[0]<dates[1]:raise ValueError('before date must precede after date')

def raster(path,bands=None,reference=None,max_pixels=1048576):
    with rasterio.open(path) as ds:
        if ds.driver!='GTiff' or ds.crs is None:raise ValueError('Georeferenced GeoTIFF required')
        if not np.isfinite(tuple(ds.transform)).all() or abs(ds.transform.determinant)==0:raise ValueError('Invalid grid transform')
        if ds.width*ds.height>max_pixels:raise ValueError('Raster exceeds pixel budget; prepare a smaller subset')
        grid={'width':ds.width,'height':ds.height,'crs':ds.crs,'transform':ds.transform}
        if reference and (grid['width']!=reference['width'] or grid['height']!=reference['height'] or grid['crs']!=reference['crs'] or not np.allclose(tuple(grid['transform']),tuple(reference['transform']),rtol=0,atol=1e-9)):
            raise ValueError('Input grids differ; no automatic resampling or registration')
        if bands is None:bands=list(range(1,ds.count+1))
        if not bands or len(set(bands))!=len(bands) or any(isinstance(x,bool) or not isinstance(x,int) or not 1<=x<=ds.count for x in bands):raise ValueError('Invalid one-based band indices')
        if len(bands)>64 or len(bands)*ds.width*ds.height>33554432:raise ValueError('Selected raster cube exceeds the bounded memory budget')
        arr=ds.read(bands,masked=True).astype(np.float64)
        values=arr.filled(np.nan);valid=(~np.ma.getmaskarray(arr)&np.isfinite(values)).all(axis=0)
    return values,valid,grid

def quality(value,base,grid,files):
    p=local_file(value,base);files.add(p);a,v,_=raster(p,[1],grid)
    if not np.isin(a[0,v],[0,1]).all():raise ValueError('valid_mask must contain 0/1')
    return v&(a[0]==1)

def sha256(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def output_directory(output_dir,prefix,inputs):
    out=absolute(output_dir,'output_dir')
    if out.exists() and not out.is_dir():raise ValueError('output_dir must be a directory')
    # Never overwrite inputs: results live in a unique new child directory.
    run_id=prefix+'_'+uuid4().hex;d=out/run_id;d.mkdir(parents=True,exist_ok=False)
    return run_id,d

def write_raster(directory,kind,values,grid,nodata,labels=None):
    path=directory/(kind+'.tif');values=np.asarray(values)
    if values.ndim==2:values=values[None]
    with rasterio.open(path,'w',driver='GTiff',width=grid['width'],height=grid['height'],count=len(values),dtype=values.dtype,crs=grid['crs'],transform=grid['transform'],nodata=nodata,compress='deflate') as ds:ds.write(values)
    return {'kind':kind,'path':str(path),'dtype':str(values.dtype),'nodata':nodata,'shape':[grid['height'],grid['width']],
            'crs':grid['crs'].to_string(),'transform':list(grid['transform'])[:6],**({'labels':labels} if labels else {})}

def finish(run_id,directory,summary,artifacts,diagnostics,warnings,provenance,started,inputs):
    record=directory/'result.json';artifacts.append({'kind':'run_record','path':str(record)})
    provenance={**provenance,'inputs_sha256':{str(p):sha256(p) for p in sorted(inputs)}}
    result={'schema_version':'0.1','run_id':run_id,'summary':summary,'artifacts':artifacts,'diagnostics':diagnostics,'warnings':warnings,'elapsed_seconds':time.perf_counter()-started,'provenance':provenance}
    record.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');return result
