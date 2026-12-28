"""S-CCD historical initialization/update with safe, identity-bound state files.

This adapter calls the installed official native pyxccd algorithms, not an
approximation. No neural weight or GPU is required. State arrays are saved in
NPZ and loaded with allow_pickle=False; no estimator pickle is accepted.
"""
from __future__ import annotations

from contextlib import redirect_stdout
from datetime import date
import hashlib
import json
from pathlib import Path
import sys
import time
from uuid import uuid4
import zipfile

import numpy as np

BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]
VERSION = "1.1.1"
EPOCH = 723742  # Author's constants.yaml JULIAN_LANDSAT4_LAUNCH.
MODE_NAMES = {0: "void", 1: "monitor_standard", 2: "queue_initialization", 3: "monitor_snow",
              4: "queue_snow", 5: "monitor_to_queue", 11: "monitor_predictability_unconfirmed",
              12: "queue_predictability_unconfirmed", 13: "snow_predictability_unconfirmed",
              14: "snow_queue_predictability_unconfirmed", 15: "monitor_to_queue_predictability_unconfirmed"}
POLICY_KEYS = {"profile_id", "calibrated", "minimum_clear_observations", "minimum_history_days",
               "p_cg", "conse", "anomaly_pcg", "predictability_pcg", "state_intervaldays", "lam"}


def sha256(path: Path) -> str:
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def absolute_file(value, field):
    if not isinstance(value, str) or not value.strip() or not Path(value).is_absolute():
        raise ValueError(f'{field} must be a non-empty absolute local file path')
    path = Path(value).resolve()
    if not path.is_file():
        raise ValueError(f'{field} file does not exist: {path}')
    return path


def read_json(path: Path):
    if path.stat().st_size > 2 * 1024 * 1024:
        raise ValueError('JSON manifest exceeds 2 MiB')
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object')
    return value


def safe_npz(path: Path):
    with zipfile.ZipFile(path) as archive:
        if sum(item.file_size for item in archive.infolist()) > 32 * 1024 * 1024:
            raise ValueError('Time-series/state NPZ expands beyond the 32 MiB point-monitor limit')
    with np.load(path, allow_pickle=False) as source:
        arrays = {name: source[name].copy() for name in source.files}
    if any(array.dtype.hasobject for array in arrays.values()):
        raise ValueError('Object/pickled arrays are forbidden')
    return arrays


def load_policy(manifest):
    path = absolute_file(manifest.get('policy_path'), 'policy_path')
    policy = read_json(path)
    if set(policy) != POLICY_KEYS or not isinstance(policy['profile_id'], str) or not policy['profile_id']:
        raise ValueError('Policy must contain exactly the documented named S-CCD settings')
    if policy['calibrated'] is not False:
        raise ValueError('This initial service accepts explicitly uncalibrated profiles; calibrated deployment requires separate acceptance evidence')
    for name in ('minimum_clear_observations', 'minimum_history_days', 'conse'):
        if type(policy[name]) is not int:
            raise ValueError(f'Policy {name} must be an integer')
    if not 24 <= policy['minimum_clear_observations'] <= 10000 or not 730 <= policy['minimum_history_days'] <= 20000:
        raise ValueError('Policy history gates require >=24 clear observations and >=730 days; these gates are provisional, not a sufficiency guarantee')
    if not 1 <= policy['conse'] <= 8:
        raise ValueError('conse must be 1..8 for the official S-CCD API')
    for name in ('p_cg', 'anomaly_pcg', 'predictability_pcg'):
        if not isinstance(policy[name], (int, float)) or not 0.5 < policy[name] < 1:
            raise ValueError(f'{name} must be between 0.5 and 1')
    for name, lower, upper in (('state_intervaldays', 1, 366), ('lam', 0, 10000)):
        if not isinstance(policy[name], (int, float)) or not np.isfinite(policy[name]) or not lower <= policy[name] <= upper:
            raise ValueError(f'Invalid policy {name}')
    digest = sha256(path)
    if manifest.get('policy_sha256') != digest:
        raise ValueError('policy_sha256 does not match the supplied policy file')
    return policy, digest, path


def load_series(analysis_manifest):
    manifest_path = absolute_file(analysis_manifest, 'analysis_manifest')
    manifest = read_json(manifest_path)
    if manifest.get('schema_version') != '0.1':
        raise ValueError('analysis_manifest schema_version must be 0.1')
    identity = manifest.get('identity')
    if not isinstance(identity, dict) or not all(key in identity for key in ('pixel_id', 'sensor', 'processing_level', 'bands', 'units', 'spatial_reference')):
        raise ValueError('identity must declare pixel_id, sensor, processing_level, bands, units and spatial_reference')
    if identity['bands'] != BANDS or identity['units'] != 'reflectance_scaled_10000':
        raise ValueError('Standard S-CCD profile requires blue,green,red,nir,swir1,swir2 integer reflectance scaled by10000')
    if not all(isinstance(identity[key], str) and identity[key].strip() for key in ('pixel_id', 'sensor', 'processing_level')):
        raise ValueError('Pixel and sensor identity must be non-empty strings')
    spatial = identity['spatial_reference']
    if not isinstance(spatial, dict) or spatial.get('type') not in ('unreferenced_point', 'raster_pixel'):
        raise ValueError('Spatial reference must be an explicit unreferenced_point or raster_pixel')
    if spatial['type'] == 'unreferenced_point' and not spatial.get('source_id'):
        raise ValueError('Unreferenced point needs a stable source_id; coordinates are not fabricated')
    if spatial['type'] == 'raster_pixel':
        if not isinstance(spatial.get('crs'), str) or not spatial['crs'] or not isinstance(spatial.get('transform'), list) or len(spatial['transform']) != 6:
            raise ValueError('Raster identity needs crs and six affine transform numbers')
        if not np.isfinite(np.asarray(spatial['transform'], dtype=float)).all() or any(type(spatial.get(k)) is not int or spatial[k] < 0 for k in ('row', 'column')):
            raise ValueError('Invalid raster pixel grid identity')
    identity_digest = canonical_hash(identity)
    series_path = absolute_file(manifest.get('series_path'), 'series_path')
    arrays = safe_npz(series_path)
    if set(arrays) != {'dates', 'values', 'qa'}:
        raise ValueError('Series NPZ requires exactly dates, values and qa arrays')
    dates, values, qa = arrays['dates'], arrays['values'], arrays['qa']
    n = len(dates) if dates.ndim == 1 else 0
    if not 1 <= n <= 28000 or values.shape != (n, 6) or qa.shape != (n,):
        raise ValueError('Expected dates[N], values[N,6], qa[N], with 1..28000 observations')
    if not all(np.issubdtype(array.dtype, np.integer) for array in (dates, values, qa)):
        raise ValueError('Dates, scaled reflectance and QA must be integer arrays, not floating reflectance or strings')
    dates, values, qa = [np.ascontiguousarray(array, dtype=np.int64) for array in (dates, values, qa)]
    if np.any(np.diff(dates) <= 0):
        raise ValueError('Observation dates must be strictly increasing without duplicates; source preparation must be explicit')
    if dates[0] < EPOCH or dates[-1] > EPOCH + 32767:
        raise ValueError('Dates exceed the official standard S-CCD int16 days-since1982 state range')
    try:
        as_of = date.fromisoformat(manifest['as_of']).toordinal()
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError('as_of must be an ISO calendar date') from exc
    if dates[-1] > as_of:
        raise ValueError('Observations later than as_of are forbidden: future leakage')
    if not np.isin(qa, [0, 1, 2, 3, 4, 255]).all():
        raise ValueError('QA must use official cfmask 0 clear,1 water,2 shadow,3 snow,4 cloud,255 fill; convert sensor bits explicitly first')
    clear = qa == 0
    if np.any((values[clear] <= 0) | (values[clear] >= 10000)):
        raise ValueError('Clear standard-profile spectral values must be strictly between0 and10000; flag fill/invalid observations through QA')
    if np.any((values < -9999) | (values > 65535)):
        raise ValueError('Spectral integer range is invalid')
    policy, policy_digest, policy_path = load_policy(manifest)
    return {'manifest_path': manifest_path, 'manifest': manifest, 'identity': identity, 'identity_sha256': identity_digest,
            'dates': dates, 'values': values, 'qa': qa, 'series_path': series_path,
            'policy': policy, 'policy_sha256': policy_digest, 'policy_path': policy_path,
            'clear_count': int(clear.sum()), 'as_of': as_of}


def _arrays(pack):
    return {key: np.asarray(getattr(pack, key)) for key in ('rec_cg', 'min_rmse', 'nrt_model', 'nrt_queue')}


def save_state(pack, directory, context, *, previous=None):
    arrays_path = directory / 'monitor_arrays.npz'
    np.savez_compressed(arrays_path, **_arrays(pack))
    count = len(context['dates']) + (previous['observation_count'] if previous else 0)
    metadata = {'schema_version': '0.1', 'algorithm': 'official_pyxccd_sccd', 'pyxccd_version': VERSION,
                'numpy_major': int(np.__version__.split('.')[0]), 'identity': context['identity'],
                'identity_sha256': context['identity_sha256'], 'policy': context['policy'],
                'policy_sha256': context['policy_sha256'], 'last_observation_ordinal': int(context['dates'][-1]),
                'first_observation_ordinal': previous['first_observation_ordinal'] if previous else int(context['dates'][0]),
                'observation_count': count, 'position': int(pack.position), 'nrt_mode': int(pack.nrt_mode),
                'arrays_path': str(arrays_path), 'arrays_sha256': sha256(arrays_path),
                'history_chain_sha256': canonical_hash({'previous': previous.get('history_chain_sha256') if previous else None,
                    'series_sha256': sha256(context['series_path']), 'last_date': int(context['dates'][-1])}),
                'as_of': date.fromordinal(context['as_of']).isoformat()}
    path = directory / 'monitor_state.json'
    path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    return path, arrays_path


def load_state(state_path):
    from pyxccd.common import SccdOutput, sccd_dt, nrtmodel_dt, nrtqueue_dt

    path = absolute_file(state_path, 'state_path')
    state = read_json(path)
    if state.get('schema_version') != '0.1' or state.get('algorithm') != 'official_pyxccd_sccd' or state.get('pyxccd_version') != VERSION:
        raise ValueError('Unsupported state schema, algorithm or pyxccd version')
    if state.get('numpy_major') != int(np.__version__.split('.')[0]):
        raise ValueError('State NumPy ABI differs; use the original locked environment')
    if state.get('identity_sha256') != canonical_hash(state['identity']):
        raise ValueError('State identity hash mismatch')
    arrays_path = absolute_file(state.get('arrays_path'), 'arrays_path')
    if arrays_path.parent != path.parent or sha256(arrays_path) != state.get('arrays_sha256'):
        raise ValueError('State arrays must share the state directory and match its SHA256')
    arrays = safe_npz(arrays_path)
    if set(arrays) != {'rec_cg', 'min_rmse', 'nrt_model', 'nrt_queue'}:
        raise ValueError('Unexpected state arrays')
    for name, dtype, limit in (('rec_cg', sccd_dt, 40), ('nrt_model', nrtmodel_dt, 1), ('nrt_queue', nrtqueue_dt, 240)):
        array = arrays[name]
        if array.ndim > 1 or array.size > limit or (array.size and array.dtype != dtype):
            raise ValueError(f'Unsafe or incompatible native {name} state')
        if not array.size:
            arrays[name] = np.asarray([], dtype=np.float64)
    if arrays['min_rmse'].shape != (6,) or arrays['min_rmse'].dtype != np.dtype('int16') or np.any(arrays['min_rmse'] < 0):
        raise ValueError('Invalid native minimum RMSE state')
    if type(state.get('position')) is not int or not 1 <= state['position'] <= 2147483647 or state.get('nrt_mode') not in MODE_NAMES:
        raise ValueError('Invalid native state scalar')
    if not arrays['nrt_model'].size and state['nrt_mode'] in (1,3,5,11,13,15):
        raise ValueError('Monitoring mode is missing its native model')
    pack = SccdOutput(state['position'], arrays['rec_cg'], arrays['min_rmse'], state['nrt_mode'], arrays['nrt_model'], arrays['nrt_queue'])
    return pack, state, path


def summarize(pack):
    has_model = bool(np.asarray(pack.nrt_model).size)
    breaks = []
    for record in np.atleast_1d(pack.rec_cg):
        breaks.append({'start_ordinal': int(record['t_start']), 'break_ordinal': int(record['t_break']),
                       'num_observations': int(record['num_obs']), 'rmse': record['rmse'].tolist(),
                       'magnitude': record['magnitude'].tolist()})
    result = {'nrt_mode': int(pack.nrt_mode), 'nrt_mode_name': MODE_NAMES.get(int(pack.nrt_mode), 'unknown'),
              'model_initialized': has_model, 'monitoring_ready': has_model and pack.nrt_mode in (1,5),
              'completed_spectral_breaks': breaks, 'queue_observations': int(np.asarray(pack.nrt_queue).size),
              'cause_identified': False, 'crop_type_identified': False}
    current = None
    if has_model:
        model = np.atleast_1d(pack.nrt_model)[0]
        result['consecutive_anomaly_observations'] = int(model['anomaly_conse'])
        result['native_scaled_change_magnitude'] = int(model['norm_cm']) if int(model['norm_cm']) != -9999 else None
        result['native_scaled_change_angle'] = int(model['cm_angle']) if int(model['cm_angle']) != -9999 else None
        current = {name: model[name].tolist() for name in model.dtype.names}
        current['bands'] = BANDS
        current['field_meaning'] = 'Official S-CCD native fields; nrt_coefs are current harmonic model coefficients, not crop labels or calibrated confidence'
    return result, current


def process(analysis_manifest: str, output_dir: str, state_path: str | None = None):
    import pyxccd

    if pyxccd.__version__ != VERSION:
        raise RuntimeError(f'This profile requires pyxccd {VERSION}')
    start = time.perf_counter()
    context = load_series(analysis_manifest)
    policy = context['policy']
    dates, values, qa = context['dates'], context['values'], context['qa']
    previous = None
    pack = None
    if state_path is None:
        clear_dates = dates[qa == 0]
        if context['clear_count'] < policy['minimum_clear_observations'] or len(clear_dates) < 2 or clear_dates[-1]-clear_dates[0] < policy['minimum_history_days']:
            raise ValueError('Insufficient clear historical observations/span for this provisional initialization policy; provide more historical data')
    else:
        pack, previous, _ = load_state(state_path)
        if previous['identity_sha256'] != context['identity_sha256']:
            raise ValueError('State pixel/sensor/grid/band/unit identity differs from new observations')
        if previous['policy_sha256'] != context['policy_sha256'] or previous['policy'] != policy:
            raise ValueError('Update policy differs from frozen initialization policy; explicitly reinitialize instead')
        if int(dates[0]) <= previous['last_observation_ordinal']:
            raise ValueError('Update observations must be strictly later than saved state; duplicate/replayed/backward observations forbidden')
    out = Path(output_dir).expanduser()
    if not out.is_absolute() or (out.exists() and not out.is_dir()):
        raise ValueError('output_dir must be an absolute directory path')
    arguments = [dates, *[values[:, i] for i in range(6)], qa]
    with redirect_stdout(sys.stderr):
        if pack is None:
            pack, seasonal_states = pyxccd.sccd_detect(*arguments, p_cg=policy['p_cg'], conse=policy['conse'],
                anomaly_pcg=policy['anomaly_pcg'], state_intervaldays=policy['state_intervaldays'], lam=policy['lam'])
        else:
            pack = pyxccd.sccd_update(pack, *arguments, p_cg=policy['p_cg'], conse=policy['conse'],
                anomaly_pcg=policy['anomaly_pcg'], predictability_pcg=policy['predictability_pcg'], lam=policy['lam'])
            seasonal_states = None
    run_id = f'sccd_{uuid4().hex}'
    directory = out.resolve() / run_id
    directory.mkdir(parents=True, exist_ok=False)
    state_file, arrays_file = save_state(pack, directory, context, previous=previous)
    diagnostics, current = summarize(pack)
    diagnostics.update({'operation': 'initialize' if previous is None else 'update',
                        'new_observations': len(dates), 'new_clear_observations': context['clear_count'],
                        'last_observation': date.fromordinal(int(dates[-1])).isoformat(),
                        'policy_calibrated': False, 'analysis_as_of': date.fromordinal(context['as_of']).isoformat()})
    artifacts = [{'kind': 'monitor_state', 'path': str(state_file)}, {'kind': 'monitor_arrays', 'path': str(arrays_file), 'format': 'NPZ; no pickle'}]
    if seasonal_states is not None:
        seasonal_path = directory / 'seasonal_states.csv'
        seasonal_states.to_csv(seasonal_path, index=False)
        artifacts.append({'kind': 'seasonal_states', 'path': str(seasonal_path), 'columns': list(seasonal_states.columns),
                          'scope': 'historical initialization states, may be retrospective within history; not causal labels or previously-issued online alerts'})
    if current is not None:
        current_path = directory / 'current_model.json'
        current_path.write_text(json.dumps(current, allow_nan=False, indent=2), encoding='utf-8')
        artifacts.append({'kind': 'current_model', 'path': str(current_path)})
    record_path = directory / 'result.json'
    artifacts.append({'kind': 'run_record', 'path': str(record_path)})
    result = {'schema_version': '0.1', 'run_id': run_id,
              'summary': f"Official S-CCD processed {len(dates)} observations; native mode={pack.nrt_mode}, monitoring_ready={diagnostics['monitoring_ready']}.",
              'artifacts': artifacts, 'diagnostics': diagnostics,
              'warnings': ['Single-pixel/representative-point standard six-band monitoring, not automatic whole-field classification.',
                           'Algorithm defaults/history gates are uncalibrated for agriculture; spectral anomalies do not identify drought, pests, crop type or permanent land-use conversion.',
                           'Historical initialization is retrospective through as_of; only subsequent strictly-new observations count as online updates.',
                           'Reported break onset can precede processing/as_of; operational alert issue dates and detection delay have not been evaluated.'],
              'elapsed_seconds': time.perf_counter()-start,
              'provenance': {'algorithm': 'S-CCD', 'implementation': 'official pyxccd native Windows wheel',
                             'pyxccd_version': pyxccd.__version__, 'numpy_version': np.__version__, 'python_executable': sys.executable,
                             'device': 'cpu', 'weights': 'not applicable', 'identity': context['identity'],
                             'policy': policy, 'policy_sha256': context['policy_sha256'],
                             'inputs': {'analysis_manifest': str(context['manifest_path']), 'series_path': str(context['series_path']),
                                        'series_sha256': sha256(context['series_path']), 'previous_state': state_path},
                             'sensor_preparation': context['manifest'].get('source_preparation', 'caller-supplied canonical bands/QA'),
                             'elapsed_includes_native_processing_and_artifact_writes': True, 'elapsed_excludes_final_record_write': True}}
    record_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    return result
