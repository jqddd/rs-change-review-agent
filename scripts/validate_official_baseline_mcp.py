"""Compare fresh MCP predictions with the audited original-domain benchmark.

Only the three input-layout-aligned adapters are exercised. This is execution
integration evidence, not another accuracy benchmark or an LLM selection test.
"""
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
from agent_framework.mcp_bridge import MCPBridge, load_services
from evaluation.core import read_json, sha256_file, write_json


def main():
    benchmark = ROOT / 'reports/official-baselines-20261208/full-v1'
    validation = read_json(benchmark / 'validation.json')
    if not validation.get('passed') or validation['study_sha256'] != sha256_file(benchmark / 'study.json'):
        raise ValueError('Complete audited benchmark required before MCP comparison')
    study = read_json(benchmark / 'study.json')
    out = ROOT / 'outputs/official-baseline-mcp' / uuid4().hex[:8]
    bridge = MCPBridge(load_services(ROOT / 'configs/agent/services.json', 'snunet,ddpm_cd,mci_road'),
                       out, device='cuda', startup_timeout=120, tool_timeout=240)
    bridge.discover()
    if bridge.discovery_errors:
        raise ValueError(bridge.discovery_errors)
    checks = []
    for name in ('snunet_tile', 'ddpm_cd', 'mci'):
        profile = study['profiles'][name]
        rows = read_json(benchmark / name / 'rows.json')
        sample_lookup = {(s['dataset_id'], s['id']): s
                         for s in profile['native_samples'] + study['external_samples']}
        for phase in ('official_test', 'external'):
            # Select a nonempty prediction for execution checking, without using
            # truth to choose a favorable precision/recall example.
            candidates = [r for r in rows if r['phase'] == phase and r['tp'] + r['fp'] >= 128]
            if not candidates:
                raise ValueError(f'No nonempty {name}/{phase} execution-check candidate')
            saved = candidates[0]
            sample = sample_lookup[(saved['dataset_id'], saved['id'])]
            if sha256_file(saved['mask']) != saved['mask_sha256']:
                raise ValueError('Benchmark mask digest changed')
            for key, path in sample['files'].items():
                if sha256_file(path) != sample['sha256'][key]:
                    raise ValueError('Benchmark input digest changed')
            record = bridge.invoke(profile['tool'], {'image_before': sample['files']['before'],
                'image_after': sample['files']['after'], 'output_dir': str(out / 'artifacts')})
            if not record['ok']:
                raise ValueError(record)
            path = next(a['path'] for a in record['result']['artifacts'] if a['kind'] == 'mask_label')
            with Image.open(path) as image:
                actual = np.asarray(image)
            with Image.open(saved['mask']) as image:
                expected = np.asarray(image)
            if actual.shape != expected.shape:
                raise ValueError('MCP output grid differs')
            different = int(np.count_nonzero(actual != expected))
            item = {'profile': name, 'phase': phase, 'dataset_id': sample['dataset_id'], 'id': sample['id'],
                    'tool': profile['tool'], 'mask': path, 'mask_sha256': sha256_file(path),
                    'benchmark_mask_sha256': saved['mask_sha256'], 'mask_disagreement_pixels': different,
                    'changed_pixels': int(actual.sum()), 'success': different == 0}
            checks.append(item)
            write_json(out / 'checks.json', checks)
            if different:
                raise ValueError(f'MCP pixels differ from benchmark: {item}')
            print(name, phase, 'fresh MCP mask matches benchmark', flush=True)
    write_json(out / 'summary.json', {'passed': True, 'checks': checks, 'successful_calls': len(checks),
               'discovered_tools': len(bridge.tools), 'study_sha256': validation['study_sha256'],
               'validation_sha256': sha256_file(benchmark / 'validation.json'), 'scope': __doc__})
    print(out / 'summary.json', flush=True)


if __name__ == '__main__':
    main()
