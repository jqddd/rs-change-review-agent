"""T10: explicit georeferenced preprocessing and offline new-landslide inference."""
from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
import rasterio
from algorithms.bbunet import backend

FLOAT_NODATA = -9999.0
MASK_NODATA = 255


def _absolute(value, name):
    if not isinstance(value,str) or not value.strip() or not Path(value).is_absolute():
        raise ValueError(f'{name} must be an absolute local path')
    return Path(value).resolve()


def _file(value, base):
    if not isinstance(value,str) or not value.strip():
        raise ValueError('Missing local file reference')
    path = Path(value)
    if not path.is_absolute():
        path = base/path
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f'Local input file does not exist: {path}')
    return path


def _json(path):
    if path.stat().st_size > 2_000_000:
        raise ValueError('Manifest/policy JSON exceeds 2 MB limit')
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value,dict):
        raise ValueError('Manifest/policy must be a JSON object')
    return value


def _number(value, name):
    if isinstance(value,bool) or not isinstance(value,(float,int)) or not np.isfinite(value):
        raise ValueError(f'{name} must be an explicit finite number')
    return float(value)


def _grid(dataset, size):
    if dataset.driver != 'GTiff' or dataset.crs is None or not dataset.crs.is_projected:
        raise ValueError('Expected a projected georeferenced GeoTIFF, not RGB/PNG or geographic degrees')
    if (dataset.width,dataset.height) != tuple(size):
        raise ValueError(f'BBUnet requires an explicitly prepared {size[0]}x{size[1]} crop; no automatic resizing')
    transform = dataset.transform
    if not np.isfinite(tuple(transform)).all() or transform.a<=0 or transform.e>=0 or abs(transform.b)>1e-9 or abs(transform.d)>1e-9:
        raise ValueError('A finite north-up, non-rotated 10m projected grid is required')
    try:
        unit,factor=dataset.crs.linear_units_factor
    except Exception as exc:
        raise ValueError('Cannot establish grid linear units') from exc
    if not np.allclose([transform.a*factor,-transform.e*factor],[10,10],rtol=0,atol=1e-6):
        raise ValueError('BBUnet task requires the prepared 10m reference grid')
    return {'width':dataset.width,'height':dataset.height,'crs':dataset.crs,'transform':transform}


def _read(path, band, size, reference):
    if isinstance(band,bool) or not isinstance(band,int) or band<1:
        raise ValueError('Raster band must be a positive one-based integer')
    with rasterio.open(path) as dataset:
        grid = _grid(dataset,size)
        if reference is not None and (grid['width']!=reference['width'] or grid['height']!=reference['height']
                or grid['crs']!=reference['crs'] or not np.allclose(tuple(grid['transform']),tuple(reference['transform']),rtol=0,atol=1e-9)):
            raise ValueError('Input grids differ (shape/CRS/transform); align all layers outside this tool')
        if band>dataset.count:
            raise ValueError('Requested raster band does not exist')
        raw = dataset.read(band,masked=True)
        values = raw.astype(np.float64).filled(np.nan)
        valid = ~np.ma.getmaskarray(raw) & np.isfinite(values)
        description = dataset.descriptions[band-1]
    return values,valid,grid,description


def prepare_inputs(analysis_manifest):
    path = _absolute(analysis_manifest,'analysis_manifest')
    if not path.is_file():
        raise ValueError(f'analysis_manifest file does not exist: {path}')
    manifest = _json(path)
    if manifest.get('schema_version')!='0.1' or manifest.get('task')!='new_landslide_bbunet' or manifest.get('sensor')!='Sentinel-2':
        raise ValueError('Expected schema_version=0.1, task=new_landslide_bbunet, sensor=Sentinel-2')
    profile = backend.checkpoint_profile(require_available=False)
    bands = profile['bands'];size = profile['input_size']
    reference = None
    inputs = {path}
    valid = np.ones((size[1],size[0]),bool)
    dates = []
    prepared = {}
    base = path.parent

    def read_layer(item, expected_unit, expected_band=None):
        nonlocal reference,valid
        if not isinstance(item,dict) or item.get('unit')!=expected_unit:
            raise ValueError(f'Each layer needs explicit unit={expected_unit}, scale and offset')
        scale = _number(item.get('scale'),'scale');offset = _number(item.get('offset'),'offset')
        if scale<=0:
            raise ValueError('scale must be positive')
        source = _file(item.get('path'),base);inputs.add(source)
        values,usable,grid,description = _read(source,item.get('band'),size,reference)
        reference = reference or grid
        if expected_band is not None:
            if item.get('band_name')!=expected_band:
                raise ValueError('Manifest band_name/order must match the pinned checkpoint BANDS')
            known = set(backend.DEFAULT_BANDS)
            if description in known and description != expected_band:
                raise ValueError('Raster band description contradicts the manifest spectral band_name')
        values = values*scale+offset
        usable &= np.isfinite(values)
        valid &= usable
        return values,usable

    def read_quality(value):
        nonlocal reference,valid
        source = _file(value,base);inputs.add(source)
        values,usable,grid,_ = _read(source,1,size,reference)
        reference=reference or grid
        if not np.isin(values[usable],[0,1]).all():
            raise ValueError('valid_mask must contain only 0/1, with optional declared NoData')
        valid &= usable & (values==1)

    for phase in ('before','after'):
        observation = manifest.get(phase)
        if not isinstance(observation,dict) or observation.get('processing_level')!='L2A':
            raise ValueError('Both observations require Sentinel-2 L2A surface reflectance processing_level=L2A')
        try:
            dates.append(date.fromisoformat(observation['date']))
        except (KeyError,TypeError,ValueError) as exc:
            raise ValueError('Each observation requires an ISO date') from exc
        layers = observation.get('bands')
        if not isinstance(layers,list) or len(layers)!=len(bands):
            raise ValueError(f'Expected all {len(bands)} checkpoint spectral bands in declared order; RGB is unsupported')
        values = []
        for item,name in zip(layers,bands):
            data,usable = read_layer(item,'surface_reflectance',name)
            # Official dataset clips raw/10000. Manifest scale/offset first converts
            # storage values to that same physical surface-reflectance quantity.
            values.append(np.clip(data,0,1))
        prepared[phase] = np.stack(values).astype(np.float32)
        read_quality(observation.get('valid_mask'))
    try:
        event = date.fromisoformat(manifest['event_date'])
    except (KeyError,TypeError,ValueError) as exc:
        raise ValueError('An explicit event_date is required') from exc
    if not dates[0] < event <= dates[1]:
        raise ValueError('Dates must satisfy before < event_date <= after; do not swap time order')

    terrain = manifest.get('terrain')
    if not isinstance(terrain,dict) or terrain.get('aspect_encoding')!='degrees_clockwise_from_north':
        raise ValueError('Prepared terrain and aspect_encoding=degrees_clockwise_from_north are required; no zero-DEM fallback')
    read_quality(terrain.get('valid_mask'))
    elevation,elevation_valid = read_layer(terrain.get('elevation'),'metre')
    slope,slope_valid = read_layer(terrain.get('slope'),'degree')
    aspect,aspect_valid = read_layer(terrain.get('aspect'),'degree')
    if np.any((slope[valid]<0)|(slope[valid]>90)):
        raise ValueError('Terrain slope must be in degrees [0,90]')
    if np.any((aspect[valid]<0)|(aspect[valid]>360)):
        raise ValueError('Terrain aspect must be degrees [0,360]; precomputed sine/cosine inputs are unsupported')
    # Preserve the author's pi/360 half-angle encoding, including aspect modulo 360.
    # Replacing this with standard sin/cos(pi/180) changes the task model input.
    angle = np.remainder(aspect,360)*np.pi/360
    prepared['terrain'] = np.stack([elevation/3000,slope/90,(np.sin(angle)+1)/2,(np.cos(angle)+1)/2]).astype(np.float32)
    if not valid.any():
        raise ValueError('No valid pixels after all spectral/terrain/quality intersections')
    for name in ('before','after','terrain'):
        prepared[name][:,~valid] = 0
        if not np.isfinite(prepared[name]).all():
            raise ValueError('Non-finite normalized model input')
    policy_path = _file(manifest.get('policy_path'),base);inputs.add(policy_path)
    policy = _json(policy_path)
    threshold = _number(policy.get('probability_threshold'),'probability_threshold')
    if (not isinstance(policy.get('profile_id'),str) or not policy['profile_id'].strip()
            or policy.get('method')!='official_bbunet_sigmoid_threshold'
            or policy.get('calibration_status')!='experimental' or not 0 < threshold < 1):
        raise ValueError('Requires a named experimental BBUnet policy and probability_threshold in (0,1)')
    return {**prepared,'valid':valid,'grid':reference,'manifest':manifest,'manifest_path':path,
            'input_paths':sorted(inputs),'policy':policy,'policy_path':policy_path,'bands':bands}


def run_manifest(analysis_manifest, output_dir):
    started = time.perf_counter()
    output = _absolute(output_dir,'output_dir')
    if output.exists() and not output.is_dir():
        raise ValueError('output_dir must be a directory')
    prepared = prepare_inputs(analysis_manifest)
    model = backend.get_backend()
    probability = model.predict(prepared['before'],prepared['after'],prepared['terrain'])
    valid = prepared['valid']
    if not isinstance(probability,np.ndarray) or probability.shape!=valid.shape or not np.isfinite(probability).all() or np.any((probability<0)|(probability>1)):
        raise RuntimeError('Backend must return finite HxW probability values in [0,1]')
    threshold = prepared['policy']['probability_threshold']
    mask = np.full(valid.shape,MASK_NODATA,dtype=np.uint8)
    mask[valid] = (probability[valid] > threshold).astype(np.uint8)
    run_id = 'bbunet_'+uuid4().hex
    directory = output/run_id
    directory.mkdir(parents=True,exist_ok=False)
    grid = prepared['grid']
    artifacts = []
    probability_out = np.where(valid,probability,FLOAT_NODATA).astype(np.float32)
    for kind,array,nodata,labels in [
        ('landslide_probability',probability_out,FLOAT_NODATA,None),
        ('mask_label',mask,MASK_NODATA,{'0':'below_threshold','1':'new_landslide_candidate','255':'invalid'}),
        ('valid_mask',valid.astype(np.uint8),None,{'0':'invalid','1':'valid'})]:
        path = directory/(kind+'.tif')
        with rasterio.open(path,'w',driver='GTiff',**grid,count=1,dtype=array.dtype,nodata=nodata,compress='deflate') as dataset:
            dataset.write(array,1)
        artifact = {'kind':kind,'path':str(path),'encoding':str(array.dtype),'nodata':nodata,
                    'shape':list(valid.shape),'crs':grid['crs'].to_string(),'transform':list(grid['transform'])[:6]}
        if labels is not None:
            artifact['labels']=labels
        artifacts.append(artifact)
    record_path = directory/'result.json'
    artifacts.append({'kind':'run_record','path':str(record_path)})
    record = {'schema_version':'0.1','run_id':run_id,
        'summary':f'{int((mask==1).sum())} provisional new-landslide candidate pixels; independent event accuracy is unvalidated.',
        'artifacts':artifacts,
        'diagnostics':{'candidate_pixels':int((mask==1).sum()),'valid_pixels':int(valid.sum()),
            'invalid_pixels':int((~valid).sum()),'policy':prepared['policy'],
            'policy_sha256':backend.file_sha256(prepared['policy_path']),
            'threshold_calibrated':False,'threshold_comparison':'strict_greater_than',
            'grid_alignment':'metadata match only; no registration estimated',
            'terrain_model_channels':['elevation/3000','slope/90','(sin(aspect*pi/360)+1)/2','(cos(aspect*pi/360)+1)/2'],
            'aspect_degrees_modulo_360':True,'whole_scene_tiling':False},
        'warnings':['Research task-model output; threshold and independent real-scene accuracy have not been validated.',
            'Invalid pixels are filled with zero after normalization before CNN inference and masked out in output; they may influence nearby valid pixels through the receptive field.',
            'Uses author-specific half-angle terrain encoding pi/360, not conventional aspect sine/cosine pi/180.',
            'Requires prepared cloud/quality masks and terrain. No automatic acquisition, registration, resampling or DEM derivation.'],
        'elapsed_seconds':time.perf_counter()-started,
        'provenance':{**model.provenance(),'source':prepared['manifest'].get('source',{'kind':'unspecified'}),
            'bands':prepared['bands'],'spectral_preprocessing':'explicit storage scale/offset to reflectance, then author clip [0,1]',
            'inputs':[{'path':str(path),'sha256':backend.file_sha256(path)} for path in prepared['input_paths']]}}
    record_path.write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return record
