"""Local, CPU-only processing of exported Dynamic World probabilities.

This is an explicit candidate-generation policy built on an existing product,
not a newly trained crop classifier or proof of permanent/legal land use.
No online account, download or authentication is performed by this module.
"""
from __future__ import annotations

from datetime import date
import hashlib
import json
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
import rasterio

BANDS = ['water', 'trees', 'grass', 'flooded_vegetation', 'crops',
         'shrub_and_scrub', 'built', 'bare', 'snow_and_ice']
LABELS = {str(i): name for i, name in enumerate(BANDS)}
LABELS['255'] = 'invalid_or_insufficient_observations'
DATASET = 'GOOGLE/DYNAMICWORLD/V1'
SOURCE_URL = 'https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1'


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def absolute_file(value, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{field} must be an absolute local file path')
    path = Path(value).expanduser()
    if not path.is_absolute() or not path.is_file():
        raise ValueError(f'{field}: absolute local file does not exist: {path}')
    return path.resolve()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'Expected a JSON object: {path}')
    return value


def finite_number(value, name, lower, upper):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not lower <= value <= upper:
        raise ValueError(f'{name} must be finite in [{lower},{upper}]')
    return float(value)


def integer(value, name, lower, upper):
    if isinstance(value, bool) or not isinstance(value, int) or not lower <= value <= upper:
        raise ValueError(f'{name} must be an integer in [{lower},{upper}]')
    return value


def load_policy(manifest: dict) -> tuple[dict, Path, str]:
    path = absolute_file(manifest.get('policy_path'), 'policy_path')
    digest = sha256(path)
    if manifest.get('policy_sha256') != digest:
        raise ValueError('policy_sha256 does not match the policy file; freeze the policy before analysis')
    policy = read_json(path)
    if not isinstance(policy.get('policy_id'), str) or not policy['policy_id'].strip():
        raise ValueError('Policy requires a named policy_id')
    if policy.get('dataset') != DATASET:
        raise ValueError('Policy must name the Dynamic World V1 probability product')
    if policy.get('calibration_status') != 'experimental_unvalidated':
        raise ValueError('This first implementation accepts explicitly experimental_unvalidated candidate policies only; business calibration is not independently verified')
    for name in ('crop_probability_threshold', 'built_probability_threshold', 'min_target_support_fraction'):
        finite_number(policy.get(name), name, 0.01, 1.0)
    for name in ('min_valid_observations', 'min_target_observations'):
        integer(policy.get(name), name, 2, 256)
    for name in ('min_observation_span_days', 'min_target_span_days'):
        integer(policy.get(name), name, 1, 365)
    integer(policy.get('max_observation_gap_days'), 'max_observation_gap_days', 1, 365)
    finite_number(policy.get('probability_sum_tolerance'), 'probability_sum_tolerance', 0.000001, 0.05)
    integer(policy.get('max_pixels'), 'max_pixels', 1, 1048576)
    integer(policy.get('max_observations'), 'max_observations', 4, 256)
    return policy, path, digest


def parse_date(value, field) -> date:
    if not isinstance(value, str):
        raise ValueError(f'{field} must be an ISO date YYYY-MM-DD')
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f'{field} must be an ISO date YYYY-MM-DD') from exc
    if value != parsed.isoformat():
        raise ValueError(f'{field} must be an ISO date YYYY-MM-DD')
    return parsed


def load_manifest(path: Path):
    manifest = read_json(path)
    if manifest.get('schema_version') != '0.1' or manifest.get('dataset') != DATASET:
        raise ValueError('Manifest must use schema_version 0.1 and dataset GOOGLE/DYNAMICWORLD/V1')
    if manifest.get('probability_band_order') != BANDS:
        raise ValueError('probability_band_order must exactly declare the nine official Dynamic World bands')
    provenance = manifest.get('source')
    if not isinstance(provenance, dict) or provenance.get('kind') not in {'synthetic_fixture', 'exported_dynamic_world'}:
        raise ValueError('source.kind must explicitly identify synthetic_fixture or exported_dynamic_world')
    if not isinstance(provenance.get('description'), str) or not provenance['description'].strip():
        raise ValueError('source.description must state how these probability products were prepared')
    policy, policy_path, digest = load_policy(manifest)
    windows = manifest.get('windows')
    if not isinstance(windows, dict) or set(windows) != {'before', 'after'}:
        raise ValueError('windows must explicitly define before and after start/end dates')
    bounds = {}
    for period in ('before', 'after'):
        window = windows[period]
        if not isinstance(window, dict) or set(window) != {'start', 'end'}:
            raise ValueError(f'{period} window requires start and end')
        start = parse_date(window['start'], f'{period}.start')
        end = parse_date(window['end'], f'{period}.end')
        if not 0 < (end-start).days <= 366:
            raise ValueError(f'{period} window must span 1..366 days')
        bounds[period] = start, end
    if bounds['before'][1] >= bounds['after'][0]:
        raise ValueError('before window must end strictly before after window starts; windows may not overlap')
    for i in (0, 1):
        if (bounds['before'][i].month, bounds['before'][i].day) != (bounds['after'][i].month, bounds['after'][i].day):
            raise ValueError('Before and after windows must have matching calendar-season boundaries; no implicit seasonal matching')
    observations = manifest.get('observations')
    if not isinstance(observations, list) or not 4 <= len(observations) <= policy['max_observations']:
        raise ValueError('observations must contain multiple dated probability rasters within policy limits')
    periods = {'before': [], 'after': []}
    seen_dates, seen_paths, seen_ids = set(), set(), set()
    for observation in observations:
        if not isinstance(observation, dict):
            raise ValueError('Each observation must be an object')
        period, identity = observation.get('period'), observation.get('id')
        if period not in periods or not isinstance(identity, str) or not identity.strip() or identity in seen_ids:
            raise ValueError('Observation id must be unique and period must be before or after')
        day = parse_date(observation.get('date'), 'observation.date')
        if day in seen_dates or not bounds[period][0] <= day <= bounds[period][1]:
            raise ValueError('Each observation date must be unique and belong to its declared window; same-day mosaics must be prepared first')
        probability = absolute_file(observation.get('probabilities'), 'observation.probabilities')
        if probability in seen_paths:
            raise ValueError('Probability files may not be reused as independent observations')
        quality = absolute_file(observation.get('valid_mask'), 'observation.valid_mask')
        seen_dates.add(day); seen_paths.add(probability); seen_ids.add(identity)
        periods[period].append({**observation, 'day': day, 'probability_path': probability, 'quality_path': quality})
    for period in periods:
        periods[period].sort(key=lambda item: item['day'])
        if len(periods[period]) < max(policy['min_valid_observations'], policy['min_target_observations']):
            raise ValueError(f'{period} has too few independent dated observations for its policy')
    return manifest, policy, policy_path, digest, periods


def validate_grid(dataset, reference=None):
    if dataset.driver != 'GTiff' or dataset.crs is None or not dataset.crs.is_projected:
        raise ValueError('Input must be a georeferenced GeoTIFF in a projected CRS; degree coordinates are not 10-metre pixels')
    try:
        _, factor = dataset.crs.linear_units_factor
    except Exception as exc:
        raise ValueError('CRS linear units must be known') from exc
    transform = dataset.transform
    if not (np.isclose(transform.b, 0) and np.isclose(transform.d, 0) and transform.a > 0 and transform.e < 0
            and np.isclose(transform.a*factor, 10, rtol=0, atol=.001)
            and np.isclose(-transform.e*factor, 10, rtol=0, atol=.001)):
        raise ValueError('Expected a north-up nominal 10m Dynamic World export; no reprojection or resampling is performed')
    grid = {'width': dataset.width, 'height': dataset.height, 'crs': dataset.crs,
            'transform': transform, 'profile': dataset.profile.copy()}
    if reference is not None and (grid['width'] != reference['width'] or grid['height'] != reference['height']
            or grid['crs'] != reference['crs'] or not grid['transform'].almost_equals(reference['transform'], precision=1e-8)):
        raise ValueError('GeoTIFF grids differ in size, CRS or affine transform; align them before calling this tool')
    return grid


def aggregate_period(observations, policy, target_id, threshold, reference=None):
    totals = count = hits = first_valid = last_valid = first_hit = last_hit = max_gap = final_hit = None
    sources = []
    for observation in observations:
        with rasterio.open(observation['probability_path']) as dataset:
            grid = validate_grid(dataset, reference)
            reference = reference or grid
            if dataset.width*dataset.height > policy['max_pixels']:
                raise ValueError('Raster exceeds policy max_pixels; prepare a smaller aligned tile')
            if dataset.count != 9 or any(not np.issubdtype(np.dtype(dtype), np.floating) for dtype in dataset.dtypes):
                raise ValueError('Probability GeoTIFF must have nine floating-point bands in 0..1; RGB and label maps are not probabilities')
            if any(dataset.descriptions) and list(dataset.descriptions) != BANDS:
                raise ValueError('GeoTIFF band descriptions conflict with the declared official Dynamic World band order')
            data = dataset.read(masked=True)
            values = np.asarray(data.data, dtype=np.float32)
            valid = ~np.ma.getmaskarray(data).any(axis=0)
        with rasterio.open(observation['quality_path']) as quality:
            validate_grid(quality, reference)
            if quality.count != 1:
                raise ValueError('valid_mask must contain exactly one band, 1=usable/cloud-free and 0=invalid')
            quality_values = quality.read(1, masked=True)
            quality_valid = ~np.ma.getmaskarray(quality_values)
            if not np.isin(quality_values.data[quality_valid], [0, 1]).all():
                raise ValueError('valid_mask values must be binary 0/1')
            valid &= quality_valid & (quality_values.data == 1)
        if not np.isfinite(values[:, valid]).all() or (values[:, valid] < 0).any() or (values[:, valid] > 1).any():
            raise ValueError('Valid probability pixels must be finite in [0,1]; declare NoData/invalid masks explicitly')
        if np.any(np.abs(values[:, valid].sum(axis=0) - 1) > policy['probability_sum_tolerance']):
            raise ValueError('Valid nine-band probabilities do not sum to one within the frozen policy tolerance')
        shape = valid.shape
        if totals is None:
            totals = np.zeros((9,*shape), dtype=np.float64)
            count, hits = np.zeros(shape,np.uint16), np.zeros(shape,np.uint16)
            first_valid, first_hit = np.zeros(shape,np.int32), np.zeros(shape,np.int32)
            last_valid, last_hit = np.zeros(shape,np.int32), np.zeros(shape,np.int32)
            max_gap = np.zeros(shape,np.int32)
            final_hit = np.zeros(shape,bool)
        day = observation['day'].toordinal()
        target = valid & (np.argmax(np.where(np.isfinite(values), values, -1),axis=0) == target_id) & (values[target_id] >= threshold)
        max_gap[valid] = np.maximum(max_gap[valid], np.where(last_valid[valid] > 0, day-last_valid[valid], 0))
        first_valid[valid & (count == 0)] = day
        first_hit[target & (hits == 0)] = day
        last_valid[valid] = day
        last_hit[target] = day
        final_hit[valid] = target[valid]
        count += valid.astype(np.uint16)
        hits += target.astype(np.uint16)
        totals += np.where(valid[None], values, 0)
        sources.append({'id':observation['id'],'date':observation['day'].isoformat(),
            'probabilities':str(observation['probability_path']),'probability_sha256':sha256(observation['probability_path']),
            'valid_mask':str(observation['quality_path']),'valid_mask_sha256':sha256(observation['quality_path'])})
    mean = np.divide(totals, count[None], out=np.zeros_like(totals), where=count[None]>0)
    observed_span = last_valid-first_valid
    target_span = last_hit-first_hit
    support_fraction = np.divide(hits,count,out=np.zeros(count.shape,np.float32),where=count>0)
    reliable = (count >= policy['min_valid_observations']) & (observed_span >= policy['min_observation_span_days']) & (max_gap <= policy['max_observation_gap_days'])
    target_supported = reliable & (hits >= policy['min_target_observations']) & (target_span >= policy['min_target_span_days']) & (support_fraction >= policy['min_target_support_fraction'])
    classes = np.argmax(mean,axis=0).astype(np.uint8)
    classes[~reliable] = 255
    return {'classes':classes, 'mean':mean, 'count':count,'target_hits':hits,
            'target_span_days':target_span,'support_fraction':support_fraction,'reliable':reliable,
            'target_supported':target_supported,'final_target_hit':final_hit,'max_gap_days':max_gap,
            'sources':sources,'grid':reference}


def write_geotiff(path, values, grid, nodata, description):
    profile = {key:grid['profile'][key] for key in ('driver','width','height','crs','transform')}
    profile.update(count=1,dtype=str(values.dtype),nodata=nodata,compress='deflate')
    with rasterio.open(path,'w',**profile) as dataset:
        dataset.write(values,1)
        dataset.set_band_description(1, description)
    with rasterio.open(path) as dataset:
        if dataset.width != grid['width'] or dataset.height != grid['height'] or dataset.crs != grid['crs'] or dataset.transform != grid['transform']:
            raise OSError(f'Output grid verification failed: {path}')


def run_analysis(analysis_manifest: str, output_dir: str) -> dict:
    started=time.perf_counter()
    manifest_path=absolute_file(analysis_manifest,'analysis_manifest')
    out=Path(output_dir).expanduser()
    if not out.is_absolute() or (out.exists() and not out.is_dir()):
        raise ValueError('output_dir must be an absolute local directory')
    manifest,policy,policy_path,policy_digest,periods=load_manifest(manifest_path)
    before=aggregate_period(periods['before'],policy,4,policy['crop_probability_threshold'])
    after=aggregate_period(periods['after'],policy,6,policy['built_probability_threshold'],before['grid'])
    valid=before['reliable'] & after['reliable']
    candidate=valid & (before['classes']==4) & (after['classes']==6) & before['target_supported'] & after['target_supported'] & after['final_target_hit']
    mask=candidate.astype(np.uint8);mask[~valid]=255
    run_id='dynamicworld_'+uuid4().hex
    run_dir=out.resolve()/run_id;run_dir.mkdir(parents=True,exist_ok=False)
    grid=before['grid']
    spatial={'shape':[grid['height'],grid['width']],'crs':grid['crs'].to_string(),
        'transform':list(grid['transform'])[:6],'reference':str(periods['before'][0]['probability_path']),
        'coordinate_system':'projected','nominal_resolution_m':[10,10],'alignment_verified':'grid metadata match only; image registration not estimated'}
    artifacts=[]
    arrays={'candidate_mask':(mask,255,{'0':'no_candidate','1':'crop_to_built_candidate','255':'invalid_or_insufficient'}),
        'landcover_before':(before['classes'],255,LABELS),'landcover_after':(after['classes'],255,LABELS),
        'valid_mask':(valid.astype(np.uint8),None,{'0':'invalid_or_insufficient','1':'usable_in_both_windows'}),
        'valid_observations_before':(before['count'],None,None),'valid_observations_after':(after['count'],None,None),
        'crop_support_count':(before['target_hits'],None,None),'built_support_count':(after['target_hits'],None,None),
        'crop_support_span_days':(before['target_span_days'].astype(np.uint16),None,None),
        'built_support_span_days':(after['target_span_days'].astype(np.uint16),None,None),
        'crop_support_fraction':(before['support_fraction'],None,None),'built_support_fraction':(after['support_fraction'],None,None)}
    for kind,(values,nodata,labels) in arrays.items():
        path=run_dir/f'{kind}.tif';write_geotiff(path,values,grid,nodata,kind)
        artifact={'kind':kind,'path':str(path),'encoding':str(values.dtype),'nodata':nodata,**spatial}
        if labels is not None:artifact['labels']=labels
        artifacts.append(artifact)
    record=run_dir/'result.json';artifacts.append({'kind':'run_record','path':str(record)})
    result={'schema_version':'0.1','run_id':run_id,
        'summary':f"{int(candidate.sum())} experimental crop-to-built candidate pixels; permanent/legal land use has not been established.",
        'artifacts':artifacts,'diagnostics':{'candidate_pixels':int(candidate.sum()),'valid_pixels':int(valid.sum()),
            'invalid_or_insufficient_pixels':int((~valid).sum()),'total_pixels':int(valid.size),'area_unit':'pixel',
            'before_observations':len(periods['before']),'after_observations':len(periods['after']),
            'threshold_calibration_verified':False,'permanent_conversion_confirmed':False,
            'season_matching':'same month/day window boundaries, not a calibrated local crop calendar',
            'after_last_observation_must_support_built':True,'elapsed_includes_input_hash_and_raster_writes':True,
            'elapsed_excludes_final_record_write':True},
        'warnings':['Experimental policy thresholds and season/persistence rules are not calibrated for business use.',
            'crops denotes observed crop cover, not legal cropland; built includes more than individual buildings.',
            'This tool reads existing local exports; Earth Engine authentication, online retrieval and real-scene accuracy are not verified.',
            'Persistence is finite-window evidence, not proof that conversion is permanent.',
            'Grid metadata matching does not prove sub-pixel registration or that cloud masks are correct.']+
            (['Synthetic fixture: functional verification only, no real Dynamic World accuracy evidence.'] if manifest['source']['kind']=='synthetic_fixture' else []),
        'elapsed_seconds':time.perf_counter()-started,
        'provenance':{'algorithm':'DynamicWorldTemporalCropToBuiltPolicy','task_id':'T06','device':'cpu','weights':'not applicable; consumes exported Dynamic World V1 probability products',
            'analysis_manifest':str(manifest_path),'manifest_sha256':sha256(manifest_path),
            'policy_path':str(policy_path),'policy_sha256':policy_digest,'policy':policy,
            'source':manifest['source'],'dataset':DATASET,'dataset_documentation':SOURCE_URL,
            'input_band_order':BANDS,'before_inputs':before['sources'],'after_inputs':after['sources'],
            'numpy':np.__version__,'rasterio':rasterio.__version__,'grid':spatial}}
    record.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result
