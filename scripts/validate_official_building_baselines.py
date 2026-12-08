"""Re-score saved masks and audit frozen source/weight/protocol identities on CPU.

--allow-incomplete writes validation-progress.json only, so an unfinished run
cannot be imported as a completed evaluation by the published registry builder.
"""
import argparse
from collections import Counter
import hashlib
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
from evaluation.core import aggregate, counts, read_json, semantic_metrics, sha256_file, write_json
from scripts.evaluate_official_building_baselines import implementation_files, load_module, truth_for

EXPECTED_NATIVE = {'tinycd': 2048, 'tinycd_whu': 744, 'bit': 2048,
                   'changeformer': 2048, 'mci': 1929, 'snunet_whole': 128,
                   'snunet_tile': 2048, 'ddpm_cd': 2048}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def actual_weight_paths(service_name):
    """Import service metadata only; never instantiate a model or use the GPU."""
    module = import_module(f'mcp_services.{service_name}.server')
    paths = [module.service.weight_path]
    if service_name == 'ddpm_cd':
        paths.append(module.diffusion)
    return [str(Path(p).resolve()) for p in paths]


def check_service_weights(profile):
    runtime = ROOT / f"mcp_services/{profile['runtime_service']}/.venv/Scripts/python.exe"
    probe = subprocess.run([str(runtime), str(Path(__file__).resolve()),
                            '--weight-paths', profile['service']], cwd=ROOT,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                           encoding='utf-8', timeout=60,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    require(probe.returncode == 0, 'Service metadata probe failed: ' + probe.stderr[-2000:])
    paths = json.loads(probe.stdout.strip().splitlines()[-1])
    actual = {sha256_file(p) for p in paths}
    expected = {item['sha256'] for item in profile['weights']}
    require(actual == expected, f"Resolved service checkpoint differs: {profile['service']}")
    return paths


def audit_levir_sources(study):
    """Check archive bytes, extraction bytes and all 16 windows per source scene."""
    parent_manifest = read_json(ROOT / 'RS-Dataset/LEVIR-CD/official-test-manifest.json')
    windows = read_json(ROOT / 'RS-Dataset/LEVIR-CD/official-test-256-manifest.json')['samples']
    source = parent_manifest['source']
    archive = Path(source['archive'])
    require(archive.stat().st_size == source['archive_bytes'], 'LEVIR archive size changed')
    require(sha256_file(archive) == source['sha256'], 'LEVIR archive SHA256 changed')
    md5 = hashlib.md5()
    with archive.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            md5.update(block)
    require(md5.hexdigest() == source['md5'] == '07d5dd89e46f5c1359e2eca746989ed9',
            'Author LEVIR archive MD5 differs')
    grouped = {}
    for window in windows:
        grouped.setdefault(window['source_group'], []).append(window)
    expected_boxes = {(x, y, x+256, y+256) for y in range(0, 1024, 256)
                      for x in range(0, 1024, 256)}
    histogram = Counter()
    with ZipFile(archive) as zipped:
        entries = {}
        for member in zipped.infolist():
            parts = Path(member.filename).parts
            if len(parts) >= 2 and parts[-2] in ('A', 'B', 'label'):
                entries[(parts[-2], parts[-1])] = member
        for parent in parent_manifest['samples']:
            group = grouped[parent['source_group']]
            require(len(group) == 16 and {tuple(s['crop_box']) for s in group} == expected_boxes,
                    'LEVIR source does not have exactly the full sixteen-window grid')
            for phase, folder in [('before', 'A'), ('after', 'B'), ('label', 'label')]:
                path = Path(parent['files'][phase])
                require(zipped.read(entries[(folder, parent['source_group'])]) == path.read_bytes(),
                        'Extracted LEVIR parent differs from author archive')
                with Image.open(path) as image:
                    image.load()
                    if phase == 'label':
                        keys, frequencies = np.unique(np.asarray(image), return_counts=True)
                        histogram.update({str(int(k)): int(v) for k, v in zip(keys, frequencies)})
                    for window in group:
                        with Image.open(window['files'][phase]) as crop:
                            require(np.array_equal(np.asarray(crop),
                                                   np.asarray(image.crop(window['crop_box']))),
                                    'LEVIR window was resized, relabeled or otherwise changed')
    require(len(parent_manifest['samples']) == 128 and len(windows) == 2048,
            'LEVIR official test counts differ')
    return {'archive_md5': md5.hexdigest(), 'parents': 128, 'lossless_windows': 2048,
            'raw_label_histogram': dict(histogram)}


def audit_profile(name, profile, study, out, checked_files):
    directory = out / name
    identity = read_json(directory / 'identity.json')
    summary = read_json(directory / 'summary.json')
    rows = read_json(directory / 'rows.json')
    study_sha = sha256_file(out / 'study.json')
    require(identity == summary['identity'], f'{name}: identity differs between files')
    require(identity['study_sha256'] == study_sha and identity['variant'] == name,
            f'{name}: study/variant changed')
    require(identity['worker_code_sha256'] == sha256_file(ROOT / 'scripts/evaluate_official_building_baselines.py'),
            f'{name}: inference worker changed after this run')
    current_profile = dict(profile, variant=name, study_sha256=study_sha)
    require(identity['implementation_files'] == implementation_files(current_profile),
            f'{name}: current implementation differs from saved run')
    require(identity['weights'] == profile['weights'], f'{name}: weight bundle identity changed')
    for item in identity['weights']:
        require(sha256_file(ROOT / item['path']) == item['sha256'], f'{name}: weight bytes changed')
    resolved_weights = check_service_weights(profile)
    expected = [('official_test', s) for s in profile['native_samples']]
    expected += [('external', s) for s in study['external_samples']]
    require(len(profile['native_samples']) == EXPECTED_NATIVE[name] and len(rows) == len(expected),
            f'{name}: saved prediction count differs')
    require(len({(phase, s['dataset_id'], s['id']) for phase, s in expected}) == len(expected),
            f'{name}: duplicate sample identity')
    for row, (phase, sample) in zip(rows, expected):
        require((row['phase'], row['dataset_id'], row['id']) == (phase, sample['dataset_id'], sample['id']),
                f'{name}: source ordering differs')
        for key, path in sample['files'].items():
            previous = checked_files.get(path)
            require(previous is None or previous == sample['sha256'][key], 'Conflicting source digest')
            if previous is None:
                require(sha256_file(path) == sample['sha256'][key], 'Input/annotation bytes changed')
                checked_files[path] = sample['sha256'][key]
        require(sha256_file(row['mask']) == row['mask_sha256'], f'{name}: saved mask bytes changed')
        with Image.open(row['mask']) as image:
            prediction = np.asarray(image)
        label, truth, valid = truth_for(sample, profile['base_model'])
        require(prediction.dtype == np.uint8 and prediction.shape == truth.shape
                and np.isin(prediction, (0, 1)).all(), f'{name}: mask grid or encoding differs')
        calculated = counts(prediction[valid], truth[valid])
        require(all(row[k] == v for k, v in calculated.items()), f'{name}: pixel counts differ')
        require(row['valid_pixels'] == int(valid.sum())
                and row['positive_label_pixels'] == int(truth[valid].sum()), f'{name}: label counts differ')
        require(np.isfinite(row['inference_seconds']) and row['inference_seconds'] >= 0,
                f'{name}: invalid timing')
        if 'semantic_confusion' in row:
            matrix = np.asarray(row['semantic_confusion'])
            gt = np.where(label == 255, 2, np.where(label == 128, 1, 0))
            require(matrix.shape == (3, 3) and np.all(matrix >= 0)
                    and np.array_equal(matrix.sum(1), np.bincount(gt.ravel(), minlength=3)),
                    'MCI semantic label totals differ')
            require(matrix[2, 2] == row['tp'] and matrix[:2, 2].sum() == row['fp']
                    and matrix[2, :2].sum() == row['fn'], 'MCI semantic/building totals differ')
    scores = {}
    for group in summary['scores']:
        phase, domain = group.split('/')
        selected = [r for r in rows if r['phase'] == phase and r['dataset_id'] == domain]
        scores[group] = aggregate(selected)
        require(scores[group] == summary['scores'][group]
                and len(selected) == summary['sample_counts'][group], f'{name}: summary metrics differ')
    require(set(scores) == {'official_test/' + profile['native_samples'][0]['dataset_id'],
                            'external/s2looking', 'external/valaiscd'}, f'{name}: group differs')
    semantic = [r['semantic_confusion'] for r in rows if 'semantic_confusion' in r]
    if semantic:
        require(semantic_metrics(np.sum(semantic, axis=0), [0, 1, 2]) == summary['mci_three_class_scores'],
                'MCI semantic aggregate differs')
    checks = []
    for phase, file in [('official_test', directory / 'parity.json'),
                         ('external', directory / 'external-parity/parity.json')]:
        parity = read_json(file)
        require(parity['passed'] and parity['study_sha256'] == study_sha
                and parity['implementation_files'] == identity['implementation_files']
                and parity['worker_code_sha256'] == identity['worker_code_sha256'],
                f'{name}: parity identity changed')
        source_samples = profile['native_samples'] if phase == 'official_test' else study['external_samples']
        lookup = {(s['dataset_id'], s['id']): s for s in source_samples}
        require(len(parity['checks']) == 4, f'{name}: expected four parity samples per phase')
        for check in parity['checks']:
            sample = lookup[(check['dataset_id'], check['id'])]
            require(check['source_image_sha256'] == {k: sample['sha256'][k] for k in ('before', 'after')},
                    'Parity source identity differs')
            require(check['mask_disagreement_pixels'] == 0
                    and check['preprocess_max_abs_error'] <= 1e-5
                    and np.isfinite(check['logit_max_abs_error']), 'Numerical parity did not pass')
            for source, digest in check['reference_sources'].items():
                require(sha256_file(ROOT / source) == digest, 'Original reference source changed')
            checks.append(check)
    original_metric_checks = {}
    if profile['base_model'] in ('tinycd', 'tinycd_whu', 'bit', 'changeformer'):
        base = 'tinycd' if profile['base_model'] == 'tinycd_whu' else profile['base_model']
        source = ROOT / f'algorithms/{base}/{"metrics" if base == "tinycd" else "misc"}/metric_tool.py'
        module = load_module(source, 'original_metrics_' + name)
        for group, score in scores.items():
            matrix = np.array([[score['tn'], score['fp']], [score['fn'], score['tp']]], dtype=np.float64)
            original = {k: float(v) for k, v in module.cm2score(matrix).items()}
            require(abs(original['F1_1'] - score['f1']) < 1e-6
                    and abs(original['iou_1'] - score['iou']) < 1e-6,
                    f'{name}: original metric-function result differs')
            original_metric_checks[group] = original
        original_metric_checks['source'] = {'path': str(source.relative_to(ROOT)), 'sha256': sha256_file(source)}
    elif profile['base_model'] == 'mci':
        source = ROOT / 'Multi_change/utils_tool/metrics.py'
        module = load_module(source, 'original_metrics_mci')
        evaluator = module.Evaluator(3)
        evaluator.confusion_matrix = np.sum(semantic, axis=0)
        original_miou, _ = evaluator.Mean_Intersection_over_Union()
        require(abs(float(original_miou) - summary['mci_three_class_scores']['miou']) < 1e-12,
                'Original MCI mIoU function differs')
        original_metric_checks = {'original_miou': float(original_miou),
                                  'source': {'path': str(source.relative_to(ROOT)), 'sha256': sha256_file(source)}}
    return {'native_predictions': EXPECTED_NATIVE[name], 'external_predictions': 128,
            'numerical_parity_checks': len(checks), 'mask_disagreement_pixels': 0,
            'scores': scores, 'resolved_service_weight_paths': resolved_weights,
            'original_metric_function_checks': original_metric_checks,
            'summary_sha256': sha256_file(directory / 'summary.json'),
            'rows_sha256': sha256_file(directory / 'rows.json')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?',
                        default=ROOT / 'reports/official-baselines-20261208/full-v1')
    parser.add_argument('--allow-incomplete', action='store_true')
    parser.add_argument('--weight-paths', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.weight_paths:
        print(json.dumps(actual_weight_paths(args.weight_paths)))
        return
    out = args.directory.resolve()
    study = read_json(out / 'study.json')
    require(set(study['order']) == set(EXPECTED_NATIVE), 'Unexpected profile list')
    require(Counter(s['dataset_id'] for s in study['external_samples']) == {'s2looking': 64, 'valaiscd': 64},
            'External frozen cohort differs')
    for file, digest in study['source_manifests'].items():
        require(sha256_file(ROOT / file) == digest, 'Frozen source manifest changed')
    levir = audit_levir_sources(study)
    checked_files, profiles, pending = {}, {}, []
    for name in study['order']:
        if not (out / name / 'summary.json').exists():
            pending.append(name)
            continue
        profiles[name] = audit_profile(name, study['profiles'][name], study, out, checked_files)
        print(name, 'masks, scores, source paths and protocol identity verified', flush=True)
    regression = read_json(out.parent / 'regression-summary.json')
    require(regression['passed'] and regression['tests_run'] == 42, 'Regression suite not complete')
    defaults = read_json(ROOT / 'configs/agent/domain-routing-evidence.json')
    require(len(defaults['entries']) == 4 and len(defaults['test_entries']) == 2
            and all(e['tool'] in ('rs_tinycd_detect_buildings', 'rs_tinycd_whu_detect_buildings')
                    for e in defaults['entries'] + defaults['test_entries']), 'Default routing evidence changed')
    require(not pending or args.allow_incomplete, 'Full benchmark is incomplete: ' + ', '.join(pending))
    complete = not pending
    if complete:
        summary = read_json(out / 'summary.json')
        require(summary['study_sha256'] == sha256_file(out / 'study.json'), 'Consolidated study identity changed')
        require(set(summary['profiles']) == set(EXPECTED_NATIVE), 'Consolidated profile list differs')
        for name in profiles:
            require(summary['profiles'][name] == read_json(out / name / 'summary.json'),
                    'Consolidated profile summary changed')
    native = sum(p['native_predictions'] for p in profiles.values())
    external = sum(p['external_predictions'] for p in profiles.values())
    if complete:
        require((native, external) == (13041, 1024), 'Final total prediction count differs')
    result = {'passed': complete, 'completed_profiles_passed': True, 'pending_profiles': pending,
              'study_sha256': sha256_file(out / 'study.json'), 'profiles': profiles,
              'native_predictions': native, 'external_predictions': external,
              'total_predictions': native + external,
              'numerical_parity_checks': sum(p['numerical_parity_checks'] for p in profiles.values()),
              'mask_disagreement_pixels': 0, 'regression_tests_passed': 42,
              'source_files_verified': len(checked_files), 'levir_source_verification': levir,
              'default_routing_evidence': {'sha256': sha256_file(ROOT / 'configs/agent/domain-routing-evidence.json'),
                                           'reference_entries': 4, 'test_entries': 2},
              'scope': 'Recomputed all saved binary-mask pixel scores; source, checkpoint, implementation and original-path numerical parity audited. MCI three-class score is checked against stored per-image confusion matrices, not separately saved semantic masks.',
              'limitations': ['Official test partition may have been used upstream for checkpoint selection.',
                              'WHU is a checked public mirror; exact author split and original graph unavailable.',
                              'DDPM per-pair fixed seed differs from original continuous test RNG progression.',
                              'External crops were previously examined: implementation revalidation, not a fresh blind test.',
                              'Parity checks cover test transforms/output paths and shared original networks, not complete legacy framework recreation.']}
    target = out / ('validation.json' if complete else 'validation-progress.json')
    write_json(target, result)
    print(target, flush=True)


if __name__ == '__main__':
    main()
