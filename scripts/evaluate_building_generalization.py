"""Frozen cross-dataset building-transfer screening, with native input contracts.

Seven specialized configurations share 64 RGB256 crops in each of four domains.
Changer uses real RGB1024 parent context, then crops predictions to the same
LEVIR/S2Looking cells; it is unsupported on unlocated WHU/Valais RGB256 crops.
AnyChange is a separate class-agnostic zero-change-finetuning proposal baseline.
Previously examined samples are diagnostic screening data, not a fresh blind test.
"""
import argparse
from collections import Counter
from importlib import import_module
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
from evaluation.core import aggregate, counts, digest_json, read_json, sha256_file, write_json
from scripts.evaluate_official_building_baselines import implementation_files, infer

BASE = ROOT / 'reports/official-baselines-20261208/full-v1'
OUT = ROOT / 'reports/building-generalization-20261208/frozen-v1'
CORE = ('tinycd', 'tinycd_whu', 'bit', 'changeformer', 'mci', 'snunet_tile', 'ddpm_cd')


def ordered(rows, tag):
    return sorted(rows, key=lambda r: digest_json(['building-transfer-screen-v1', tag, r['id']]))


def prepare(out):
    if (out / 'study.json').exists():
        return read_json(out / 'study.json')
    baseline = read_json(BASE / 'study.json')
    audit = read_json(BASE / 'validation.json')
    if not audit['passed'] or audit['study_sha256'] != sha256_file(BASE / 'study.json'):
        raise ValueError('Audited original-domain benchmark required')
    parents = read_json(ROOT / 'RS-Dataset/LEVIR-CD/official-test-manifest.json')['samples']
    chosen = ordered(parents, 'levir-parents')[:32]
    windows = read_json(ROOT / 'RS-Dataset/LEVIR-CD/official-test-256-manifest.json')['samples']
    samples = []
    for parent in chosen:
        group = ordered([r for r in windows if r['source_group'] == parent['source_group']], 'levir-windows')[:2]
        for row in group:
            samples.append(dict(row, source_files=parent['files'], source_sha256=parent['sha256']))
    whu = read_json(ROOT / 'RS-Dataset/WHU-CD/annotated-test-744/manifest.json')
    whu_rows = [dict(r, id=r['source_id'], dataset_id='whu', foreground=1,
                    source_group=r['source_id']) for r in whu['pairs']]
    samples += ordered(whu_rows, 'whu-test-tiles')[:64]
    samples += baseline['external_samples']
    profiles = {name: {k: v for k, v in baseline['profiles'][name].items() if k != 'native_samples'}
                for name in CORE}
    for name, profile in profiles.items():
        profile['variant'] = name
        profile['trained_on'] = 'whu' if name == 'tinycd_whu' else 'levir-mci' if name == 'mci' else 'levir'
        profile['task_scope'] = 'specialized building binary prediction'
    from mcp_services.changer_s2looking.server import service
    profiles['changer'] = {'service': 'changer_s2looking', 'runtime_service': 'changer_s2looking',
        'model_id': 'R028', 'tool': 'rs_changer_s2looking_detect_buildings', 'trained_on': 's2looking',
        'weights': [{'path': str(service.weight_path), 'sha256': sha256_file(service.weight_path)}],
        'task_scope': 'specialized building detector, native1024 full-parent context',
        'unsupported_domains': ['whu', 'valaiscd']}
    from algorithms.anychange.backend import checkpoint_profile
    checkpoint = checkpoint_profile()
    profiles['anychange'] = {'runtime_service': 'anychange', 'model_id': 'R090', 'trained_on': None,
        'weights': [{'path': checkpoint['path'], 'sha256': checkpoint['sha256']}],
        'task_scope': 'class-agnostic proposal union; no building semantic classification',
        'training_limit': 'SAM image-segmentation pretraining overlap not exhaustively audited; no change-task fine-tuning'}
    policy = dict(read_json(ROOT / 'RS-Dataset/mcp-smoke/t18/policy.json'),
        profile_id='anychange-author-default-grid32-batch8-screen-v1', points_per_side=32,
        change_confidence_threshold_degrees=155,
        description='Original SimpleMaskGenerator grid32 and AnyChange angle155 defaults; batch8 limits VRAM. Frozen before scoring; not a full paper reproduction.')
    study = {'samples': samples, 'profiles': profiles, 'order': [*CORE, 'changer', 'anychange'],
        'anychange_policy': policy, 'sampling': 'Fixed source-ID hash ordering, no label-dependent sampling; all domains 64 crops.',
        'scope': __doc__, 'baseline_study_sha256': sha256_file(BASE / 'study.json'),
        'baseline_validation_sha256': sha256_file(BASE / 'validation.json'),
        'label_rules': 'Uniform building foreground: LEVIR raw>=128, WHU/S2Looking/Valais raw==1; Valais255 ignored. Separate from author-specific original-domain label rules.',
        'acceptance': 'Report all domains, external-domain macro and worst F1; no automatic deployment promotion. No weights/threshold fitting on these labels.',
        'limits': ['Previously examined discovery cohort, not fresh blind confirmation.',
                   'Whole-parent Changer and native256 models have different context; no architecture-only causal ranking.',
                   'WHU public mirror split and exact geographic provenance limitations remain.',
                   'LEVIR-CD and LEVIR-MCI image/geographic overlap not excluded: MCI on LEVIR is not counted as external.',
                   'AnyChange is class-agnostic, not a semantic building detector.']}
    if Counter(r['dataset_id'] for r in samples) != {'levir':64, 'whu':64, 's2looking':64, 'valaiscd':64}:
        raise ValueError('Unexpected common cohort')
    write_json(out / 'study.json', study)
    return study


def truth(sample):
    with Image.open(sample['files']['label']) as image:
        label = np.asarray(image)
    if label.ndim != 2:
        raise ValueError('Expected 2D binary reference')
    valid = label != 255 if sample['dataset_id'] == 'valaiscd' else np.ones(label.shape, bool)
    target = label >= 128 if sample['dataset_id'] == 'levir' else label == 1
    return target, valid


def fingerprints(name, profile):
    if name in CORE:
        files = implementation_files(profile)
    else:
        directories = [ROOT / 'algorithms' / ('anychange' if name == 'anychange' else 'changer_s2looking')]
        if name == 'changer':
            directories.append(ROOT / 'mcp_services/changer_s2looking')
        files = {str(p.relative_to(ROOT)):sha256_file(p) for d in directories for p in d.rglob('*.py')}
    files[str(Path(__file__).relative_to(ROOT))] = sha256_file(Path(__file__))
    return files


def worker(name, out):
    import torch
    study = read_json(out / 'study.json')
    profile = study['profiles'][name]
    directory = out / name
    directory.mkdir(exist_ok=True)
    identity = {'study_sha256':sha256_file(out/'study.json'), 'implementation_files':fingerprints(name,profile),
                'weights':profile['weights'], 'torch':torch.__version__, 'device':torch.cuda.get_device_name(0)}
    for weight in profile['weights']:
        if sha256_file(ROOT / weight['path']) != weight['sha256']:
            raise ValueError('Checkpoint changed')
    if (directory/'identity.json').exists() and read_json(directory/'identity.json') != identity:
        raise ValueError('Worker identity changed; preserve this run and use another output directory')
    write_json(directory/'identity.json', identity)
    rows = read_json(directory/'rows.json') if (directory/'rows.json').exists() else []
    previous = {(r['dataset_id'],r['id']):r for r in read_json(BASE/name/'rows.json')} if name in CORE else {}
    backend = None
    parent_predictions = {}
    if name == 'changer':
        for row in rows:
            path = row['parent_mask']
            if sha256_file(path) != row['parent_mask_sha256']:
                raise ValueError('Saved whole-parent prediction changed')
            with Image.open(path) as image:
                parent_predictions[(row['dataset_id'],row['source_group'])] = (
                    np.asarray(image).copy(),row['shared_parent_seconds'],path)
    torch.set_num_threads(1 if name == 'anychange' else 4)
    torch.backends.cudnn.benchmark = False
    load_seconds = 0
    selected = [r for r in study['samples'] if r['dataset_id'] not in profile.get('unsupported_domains',[])]
    for position,sample in enumerate(selected):
        for key,path in sample['files'].items():
            if sha256_file(path) != sample['sha256'][key]:
                raise ValueError('Frozen input changed')
        if position < len(rows):
            saved = rows[position]
            if (saved['dataset_id'],saved['id']) != (sample['dataset_id'],sample['id']) or sha256_file(saved['mask']) != saved['mask_sha256']:
                raise ValueError('Saved row changed')
            continue
        cached = previous.get((sample['dataset_id'],sample['id']))
        seconds, origin, shared_parent_seconds, candidate_count = 0, 'new_inference', None, None
        if cached:
            if sha256_file(cached['mask']) != cached['mask_sha256']:
                raise ValueError('Audited cached prediction changed')
            with Image.open(cached['mask']) as image:
                mask = np.asarray(image).copy()
            seconds = cached['inference_seconds']; origin = 'audited_baseline_prediction_reuse'
        else:
            if backend is None:
                start = perf_counter()
                if name == 'anychange':
                    from algorithms.anychange.backend import AnyChangeBackend, checkpoint_profile
                    backend = AnyChangeBackend(checkpoint_profile(), 'cuda')
                else:
                    service = import_module('mcp_services.'+profile['service']+'.server').service
                    backend = service.backend_factory(service.weight_path, 'cuda')
                torch.cuda.synchronize(); load_seconds = perf_counter()-start
            start = perf_counter()
            if name == 'changer':
                key = (sample['dataset_id'], sample['source_group'])
                if key not in parent_predictions:
                    for phase,path in sample['source_files'].items():
                        if sha256_file(path) != sample['source_sha256'][phase]:
                            raise ValueError('Real source parent changed')
                    full = backend.detect(Path(sample['source_files']['before']),Path(sample['source_files']['after']))
                    elapsed = perf_counter()-start
                    parent_path = directory/'parents'/f'{key[0]}-{key[1]}.png'
                    parent_path.parent.mkdir(exist_ok=True)
                    Image.fromarray(full.astype(np.uint8)).save(parent_path)
                    parent_predictions[key] = (full,elapsed,str(parent_path))
                full,shared_parent_seconds,parent_path = parent_predictions[key]
                x0,y0,x1,y1 = sample['crop_box']
                mask = full[y0:y1,x0:x1]
                seconds = 0.0  # full-parent time is shared by two cells, recorded separately
            elif name == 'anychange':
                arrays = []
                for phase in ('before','after'):
                    with Image.open(sample['files'][phase]) as image:
                        arrays.append(np.asarray(image).copy())
                result = backend.predict(*arrays, study['anychange_policy'])
                mask = result['masks'].any(0).astype(np.uint8)
                candidate_count = len(result['masks'])
                torch.cuda.synchronize(); seconds = perf_counter()-start
            else:
                mask,_ = infer(backend,profile,sample)
                torch.cuda.synchronize(); seconds = perf_counter()-start
        target,valid = truth(sample)
        if mask.shape != target.shape or not np.isin(mask,(0,1)).all():
            raise ValueError('Prediction grid/encoding differs')
        mask_path = directory/'predictions'/f"{sample['dataset_id']}-{sample['id']}.png"
        mask_path.parent.mkdir(exist_ok=True)
        Image.fromarray(mask.astype(np.uint8)).save(mask_path)
        row = {'dataset_id':sample['dataset_id'], 'id':sample['id'], 'source_group':sample.get('source_group',sample['id']),
               **counts(mask[valid],target[valid]), 'mask':str(mask_path), 'mask_sha256':sha256_file(mask_path),
               'inference_seconds':seconds, 'origin':origin, 'shared_parent_seconds':shared_parent_seconds,
               'candidate_count':candidate_count}
        if name == 'changer':
            row['parent_mask'] = parent_path
            row['parent_mask_sha256'] = sha256_file(parent_path)
        rows.append(row)
        if len(rows)%8 == 0:
            write_json(directory/'rows.json',rows)
            print(name,len(rows),'/',len(selected),flush=True)
    write_json(directory/'rows.json', rows)
    scores = {d:aggregate([r for r in rows if r['dataset_id']==d]) for d in sorted({r['dataset_id'] for r in rows})}
    external = {d:s for d,s in scores.items() if d != profile['trained_on'] and not (name=='mci' and d=='levir')}
    summary = {'identity':identity, 'scores':scores, 'external_domains':list(external),
               'external_macro_f1':float(np.mean([s['f1'] for s in external.values()])),
               'external_worst_f1':min(s['f1'] for s in external.values()),
               'task_scope':profile['task_scope'], 'load_seconds_this_process':load_seconds,
               'sample_count':len(rows), 'unsupported_domains':profile.get('unsupported_domains',[]),
               'note':'All measured domains retained; external means declared task-training dataset differs, not audited absence from all pretraining. Changer parent time is shared, not additive per crop.'}
    write_json(directory/'summary.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--worker',choices=[*CORE,'changer','anychange'])
    parser.add_argument('--prepare-only',action='store_true')
    args = parser.parse_args(); out = args.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    study = prepare(out)
    if args.prepare_only:
        print(out/'study.json',flush=True); return
    if args.worker:
        worker(args.worker,out); return
    for name in study['order']:
        if (out/name/'summary.json').exists():
            continue
        runtime = study['profiles'][name]['runtime_service']
        with (out/(name+'.log')).open('wb') as stream:
            result = subprocess.run([str(ROOT/f'mcp_services/{runtime}/.venv/Scripts/python.exe'),str(Path(__file__).resolve()),
                '--worker',name,'--output',str(out)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode:
            print((out/(name+'.log')).read_text(encoding='utf-8',errors='replace')[-5000:],flush=True)
            raise RuntimeError(name+' failed')
        print(name,'completed',flush=True)
    write_json(out/'summary.json',{'study_sha256':sha256_file(out/'study.json'), 'scope':__doc__,
        'profiles':{name:read_json(out/name/'summary.json') for name in study['order']}})
    print(out/'summary.json',flush=True)


if __name__ == '__main__':
    main()
