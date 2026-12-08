"""Compare historical versus source-aligned masks on identical external crops.

This is a recorded implementation-version comparison, not an isolated causal
ablation of tensor layout or a new external generalization evaluation.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
from evaluation.core import aggregate, counts, read_json, sha256_file, write_json
from scripts.evaluate_official_building_baselines import truth_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-incomplete', action='store_true')
    args = parser.parse_args()
    old = ROOT / 'reports/building-external-20261208/frozen-v1'
    new = ROOT / 'reports/official-baselines-20261208/full-v1'
    study = read_json(new / 'study.json')
    old_study = read_json(old / 'study.json')
    samples = {(s['dataset_id'], s['id']): s for s in study['external_samples']}
    old_samples = {(s['dataset_id'], s['id']): s for s in old_study['samples'] if s['role'] == 'evaluation'}
    if set(samples) != set(old_samples) or any(samples[k]['sha256'] != old_samples[k]['sha256'] for k in samples):
        raise ValueError('External sample identities differ between runs')
    result, pending = {}, []
    for name in study['order']:
        if name == 'snunet_whole':
            continue  # no historical 1024 evaluation profile on these external crops
        path = new / name / 'summary.json'
        if not path.exists():
            pending.append(name)
            continue
        base = study['profiles'][name]['base_model']
        prior = read_json(old / f'{base}.json')
        current = read_json(path)
        if prior['weights'] != current['identity']['weights']:
            raise ValueError('Checkpoint identity differs; not a same-weight version comparison')
        old_rows = {(r['dataset_id'], r['id']): r for r in prior['rows'] if r['role'] == 'evaluation'}
        new_rows = {(r['dataset_id'], r['id']): r for r in read_json(new / name / 'rows.json') if r['phase'] == 'external'}
        if set(old_rows) != set(samples) or set(new_rows) != set(samples):
            raise ValueError('Prediction sample IDs differ')
        by_domain = {}
        for domain in ('s2looking', 'valaiscd'):
            before, after, disagreement = [], [], []
            for key, sample in samples.items():
                if key[0] != domain:
                    continue
                arrays = []
                for row in (old_rows[key], new_rows[key]):
                    if sha256_file(row['mask']) != row['mask_sha256']:
                        raise ValueError('Saved mask differs from its recorded hash')
                    with Image.open(row['mask']) as image:
                        arrays.append(np.asarray(image))
                _, truth, valid = truth_for(sample, base)
                for array in arrays:
                    if array.shape != truth.shape or not np.isin(array, (0, 1)).all():
                        raise ValueError('Invalid binary mask')
                before.append(counts(arrays[0][valid], truth[valid]))
                after.append(counts(arrays[1][valid], truth[valid]))
                disagreement.append(int(np.count_nonzero(arrays[0] != arrays[1])))
            by_domain[domain] = {'historical_scores': aggregate(before), 'aligned_scores': aggregate(after),
                                 'changed_masks': sum(v > 0 for v in disagreement),
                                 'mask_disagreement_pixels': sum(disagreement), 'samples': len(before)}
        result[name] = {'domains': by_domain, 'historical_report_sha256': sha256_file(old / f'{base}.json'),
                        'aligned_report_sha256': sha256_file(path)}
    if pending and not args.allow_incomplete:
        raise ValueError('Profiles still running: ' + ', '.join(pending))
    target = new / ('version-comparison-progress.json' if pending else 'version-comparison.json')
    write_json(target, {'complete': not pending, 'pending_profiles': pending, 'profiles': result,
                        'study_sha256': sha256_file(new / 'study.json'),
                        'scope': __doc__, 'excluded_profile': 'snunet_whole has no historical matching test protocol'})
    print(target, flush=True)


if __name__ == '__main__':
    main()
