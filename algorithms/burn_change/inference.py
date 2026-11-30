"""Calibrated-band dNBR calculation and explicitly provisional threshold candidates."""
from __future__ import annotations

from datetime import date
import hashlib
import json
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[2]
SENSOR_BANDS = {'Sentinel-2': {'nir': {'B8', 'B8A'}, 'swir2': {'B12'}},
                'Landsat-8': {'nir': {'SR_B5', 'B5'}, 'swir2': {'SR_B7', 'B7'}},
                'Landsat-9': {'nir': {'SR_B5', 'B5'}, 'swir2': {'SR_B7', 'B7'}}}
FLOAT_NODATA = -9999.0
MASK_NODATA = 255


def checksum(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def resolve_file(value, base: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError('File reference must be a nonempty string')
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f'Input file does not exist: {path}')
    return path


def read_json(path: Path):
    if path.stat().st_size > 2_000_000:
        raise ValueError('Manifest or policy JSON is too large')
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError('Manifest/policy must be a JSON object')
    return value


def grid_metadata(dataset):
    if dataset.driver != 'GTiff' or dataset.crs is None:
        raise ValueError('Expected georeferenced GeoTIFF, not an RGB screenshot or an unreferenced array')
    if dataset.width * dataset.height > 16_777_216:
        raise ValueError('This baseline accepts at most 16,777,216 pixels; prepare a georeferenced subset first')
    if not np.isfinite(tuple(dataset.transform)).all() or abs(dataset.transform.determinant) == 0:
        raise ValueError('Raster affine transform must be finite and invertible')
    return {'width': dataset.width, 'height': dataset.height,
            'crs': dataset.crs, 'transform': dataset.transform}


def require_same_grid(reference, current):
    if (reference['width'] != current['width'] or reference['height'] != current['height']
            or reference['crs'] != current['crs']
            or not np.allclose(tuple(reference['transform']), tuple(current['transform']), rtol=0, atol=1e-9)):
        raise ValueError('Raster grids differ (shape/CRS/affine); reproject and align outside this tool')


def read_band(spec, base, reference, role, sensor, files):
    if not isinstance(spec, dict) or spec.get('band_name') not in SENSOR_BANDS[sensor][role]:
        raise ValueError(f'{sensor} {role} requires explicit supported band_name, not an RGB channel')
    for field in ('scale', 'offset', 'band'):
        if field not in spec:
            raise ValueError(f'{role}: explicitly supply {field}; scaling is never guessed')
    scale, offset = float(spec['scale']), float(spec['offset'])
    if not np.isfinite([scale, offset]).all() or scale <= 0:
        raise ValueError('Band scale must be positive and scale/offset finite')
    index = spec['band']
    if isinstance(index, bool) or not isinstance(index, int) or index < 1:
        raise ValueError('Raster band index must be a positive integer')
    path = resolve_file(spec.get('path'), base)
    with rasterio.open(path) as dataset:
        grid = grid_metadata(dataset)
        if reference is not None:
            require_same_grid(reference, grid)
        if index > dataset.count:
            raise ValueError(f'Band index outside GeoTIFF: {path}')
        description = dataset.descriptions[index - 1]
        canonical = {f'B{i}' for i in range(1, 13)} | {'B8A'} | {f'SR_B{i}' for i in range(1, 12)}
        if description in canonical and description != spec['band_name']:
            raise ValueError('Manifest band_name contradicts the GeoTIFF band description')
        values = dataset.read(index).astype(np.float64)
        valid = (dataset.read_masks(index) > 0) & np.isfinite(values)
    values = values * scale + offset
    valid &= np.isfinite(values)
    files.add(path)
    return values, valid, grid


def read_quality(value, base, reference, files):
    path = resolve_file(value, base)
    with rasterio.open(path) as dataset:
        require_same_grid(reference, grid_metadata(dataset))
        if dataset.count != 1:
            raise ValueError('Quality mask must have one band with 0=invalid and 1=valid')
        values = dataset.read(1)
        storage_valid = dataset.read_masks(1) > 0
        if not np.isin(values[storage_valid], [0, 1]).all():
            raise ValueError('Quality mask must be binary; convert raw sensor QA outside this tool')
    files.add(path)
    return storage_valid & (values == 1)


def compute_dnbr(nir_before, swir_before, nir_after, swir_after, valid, epsilon=1e-8):
    """Unscaled convention: NBR=(NIR-SWIR2)/(NIR+SWIR2), dNBR=NBR_before-NBR_after."""
    arrays = [np.asarray(value, dtype=np.float64) for value in (nir_before, swir_before, nir_after, swir_after)]
    if any(value.shape != arrays[0].shape for value in arrays) or valid.shape != arrays[0].shape:
        raise ValueError('Spectral arrays and valid mask must share one grid')
    valid = np.asarray(valid, dtype=bool).copy()
    for values in arrays:
        valid &= np.isfinite(values)
    denominator_before = arrays[0] + arrays[1]
    denominator_after = arrays[2] + arrays[3]
    valid &= (denominator_before > epsilon) & (denominator_after > epsilon)
    before, after = np.full(valid.shape, np.nan), np.full(valid.shape, np.nan)
    np.divide(arrays[0] - arrays[1], denominator_before, out=before, where=valid)
    np.divide(arrays[2] - arrays[3], denominator_after, out=after, where=valid)
    return before, after, before - after, valid


def write_raster(path, values, grid, nodata, tags):
    with rasterio.open(path, 'w', driver='GTiff', width=grid['width'], height=grid['height'],
                       count=1, dtype=values.dtype, crs=grid['crs'], transform=grid['transform'],
                       nodata=nodata, compress='deflate') as dataset:
        dataset.write(values, 1)
        dataset.update_tags(**{key: str(value) for key, value in tags.items()})
    with rasterio.open(path) as dataset:
        require_same_grid(grid, grid_metadata(dataset))
        if dataset.count != 1 or dataset.nodata != nodata:
            raise RuntimeError('Output GeoTIFF metadata verification failed')


def run_manifest(analysis_manifest: str, output_dir: str) -> dict:
    started = time.perf_counter()
    manifest_path, out = Path(analysis_manifest).expanduser(), Path(output_dir).expanduser()
    if not manifest_path.is_absolute() or not out.is_absolute():
        raise ValueError('analysis_manifest and output_dir must be absolute local paths')
    manifest_path, out = manifest_path.resolve(), out.resolve()
    if not manifest_path.is_file():
        raise ValueError(f'Analysis manifest does not exist: {manifest_path}')
    if out.exists() and not out.is_dir():
        raise ValueError('output_dir must be a directory')
    manifest = read_json(manifest_path)
    if manifest.get('schema_version') != '0.1' or manifest.get('task') != 'burn_change_dnbr':
        raise ValueError('Expected schema_version=0.1, task=burn_change_dnbr manifest')
    sensor = manifest.get('sensor')
    if sensor not in SENSOR_BANDS:
        raise ValueError('Supported sensor profiles are Sentinel-2, Landsat-8 and Landsat-9')
    phases = [manifest.get(key) for key in ('before', 'after')]
    if not all(isinstance(phase, dict) for phase in phases):
        raise ValueError('Both before and after observation objects are required')
    dates = [date.fromisoformat(phase['date']) for phase in phases]
    if dates[0] >= dates[1]:
        raise ValueError('Before date must precede after date')
    levels = [phase.get('processing_level') for phase in phases]
    if levels[0] != levels[1] or levels[0] not in {'surface_reflectance', 'toa_reflectance'}:
        raise ValueError('Both dates must declare the same reflectance processing level')
    for role in ('nir', 'swir2'):
        if phases[0].get(role, {}).get('band_name') != phases[1].get(role, {}).get('band_name'):
            raise ValueError(f'Before and after must use the same physical {role} band')
    policy_path = resolve_file(manifest.get('policy_path', str(ROOT/'configs/policies/dnbr_research_v1.json')), manifest_path.parent)
    policy = read_json(policy_path)
    if policy.get('method') != 'dnbr_unscaled_before_minus_after' or not policy.get('profile_id'):
        raise ValueError('Expected named dNBR unscaled policy; thresholds in dNBR*1000 units are not accepted')
    threshold = float(policy['dnbr_threshold'])
    if not np.isfinite(threshold) or not 0 < threshold <= 2:
        raise ValueError('dnbr_threshold must be finite in (0,2] unscaled units')
    if policy.get('calibration_status') != 'experimental':
        raise ValueError('This first-release profile only accepts explicitly experimental policies; validated deployment needs separate acceptance evidence')
    reflectance_range = policy.get('valid_reflectance_range', [0, 1.5])
    low, high = map(float, reflectance_range)
    if not np.isfinite([low, high]).all() or low < 0 or low >= high:
        raise ValueError('Expected nonnegative, ordered valid reflectance range')
    files = {manifest_path, policy_path}
    grid, bands, quality = None, [], []
    for phase in phases:
        phase_bands, valid = [], None
        for role in ('nir', 'swir2'):
            values, band_valid, current = read_band(phase.get(role), manifest_path.parent, grid, role, sensor, files)
            grid = current if grid is None else grid
            band_valid &= (values >= low) & (values <= high)
            valid = band_valid if valid is None else valid & band_valid
            phase_bands.append(values)
        valid &= read_quality(phase.get('valid_mask'), manifest_path.parent, grid, files)
        bands.extend(phase_bands)
        quality.append(valid)
    nbr_before, nbr_after, dnbr, valid = compute_dnbr(*bands, quality[0] & quality[1])
    if not valid.any():
        raise ValueError('No valid comparable pixels after QA, NoData, reflectance and denominator checks')
    candidate = valid & (dnbr >= threshold)
    run_id = 'dnbr_' + uuid4().hex
    run_dir = out / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    spatial = {'shape': [grid['height'], grid['width']], 'crs': grid['crs'].to_string(),
               'transform': list(grid['transform'])[:6], 'coordinate_system': 'raster_crs',
               'alignment_verified': 'grid metadata only; no image registration estimated',
               'reference': str(resolve_file(phases[0]['nir']['path'], manifest_path.parent))}
    artifacts = []
    for kind, values in (('nbr_before', nbr_before), ('nbr_after', nbr_after), ('dnbr', dnbr)):
        path = run_dir / f'{kind}.tif'
        stored = np.where(valid, values, FLOAT_NODATA).astype(np.float32)
        write_raster(path, stored, grid, FLOAT_NODATA, {'quantity': kind, 'scale': 1, 'units': 'dimensionless'})
        artifacts.append({'kind': kind, 'path': str(path), 'dtype': 'float32', 'nodata': FLOAT_NODATA,
                          'units': 'dimensionless_unscaled', **spatial})
    for kind, values, nodata in (('mask_label', np.where(valid, candidate, MASK_NODATA).astype(np.uint8), MASK_NODATA),
                                  ('valid_mask', valid.astype(np.uint8), None)):
        path = run_dir / f'{kind}.tif'
        write_raster(path, values, grid, nodata, {'meaning': 'experimental burn-change candidate' if kind=='mask_label' else '1=valid,0=invalid'})
        labels = {'0': 'below_threshold', '1': 'burn_change_candidate', '255': 'invalid'} if kind=='mask_label' else {'0':'invalid','1':'valid'}
        artifacts.append({'kind': kind, 'path': str(path), 'dtype': 'uint8', 'nodata': nodata, 'labels': labels, **spatial})
    record_path = run_dir / 'result.json'
    artifacts.append({'kind':'run_record','path':str(record_path)})
    result = {'schema_version':'0.1','run_id':run_id,
        'summary':f'dNBR produced {int(candidate.sum())} threshold-exceeding candidate pixels from {int(valid.sum())} valid pixels; cause/severity not inferred.',
        'artifacts':artifacts,
        'diagnostics':{'valid_pixels':int(valid.sum()),'invalid_pixels':int(valid.size-valid.sum()),
            'candidate_pixels':int(candidate.sum()),'area_unit':'pixel','dnbr_min':float(dnbr[valid].min()),
            'dnbr_max':float(dnbr[valid].max()),'dnbr_mean':float(dnbr[valid].mean()),
            'threshold':threshold,'threshold_units':'unscaled_dnbr','calibration_status':'experimental',
            'quality_masks_supplied':True,'elapsed_excludes_final_record_write':True},
        'warnings':['This spectral-change threshold is unvalidated; seasonal change or drought can resemble burns.',
                    'Outputs are burn-change candidates, not calibrated burn severity or building damage levels.',
                    'Cloud/shadow/smoke mask correctness is supplied by the caller, not inferred by this tool.'],
        'elapsed_seconds':time.perf_counter()-started,
        'provenance':{'algorithm':'dNBR','task_id':'T09','device':'cpu','weights':'not_applicable',
            'sensor':sensor,'processing_level':levels[0],'dates':[str(value) for value in dates],
            'formula':'NBR=(NIR-SWIR2)/(NIR+SWIR2); dNBR=NBR_before-NBR_after, unscaled',
            'policy_path':str(policy_path),'policy_sha256':checksum(policy_path),'policy_profile':policy,
            'inputs_sha256':{str(path):checksum(path) for path in sorted(files)},
            'input_source':manifest.get('source',{'kind':'unspecified'}),
            'sources':['https://www.usgs.gov/landsat-missions/landsat-normalized-burn-ratio',
                       'https://burnseverity.cr.usgs.gov/ravg/background-products-applications']}}
    record_path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result
