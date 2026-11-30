"""Local parity evidence, never exposed as an MCP tool.

Run with the original change-agent environment to record original GPU masks.
Run with --compare in a service environment to compare that backend's outputs.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare', choices=['tinycd', 'mci_road'])
    parser.add_argument('--record-tiny-cpu', action='store_true', help='Record original TinyCD CPU separately from its GPU reference')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'reports/mcp-services-20261128/parity')
    args = parser.parse_args()
    import numpy as np
    import torch
    from PIL import Image
    torch.set_num_threads(4)
    before = ROOT / 'Multi_change/demo_images/A.png'
    after = ROOT / 'Multi_change/demo_images/B.png'
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = {'python': sys.version, 'torch': torch.__version__, 'device': args.device,
              'inputs_sha256': {'before': digest(before), 'after': digest(after)}}
    with redirect_stdout(sys.stderr):
        if args.record_tiny_cpu:
            sys.path.insert(0, str(ROOT / 'algorithms/tinycd'))
            from inference import TinyCD
            tiny = TinyCD(ROOT / 'algorithms/tinycd/pretrained_models/levir_best.pth', 'cpu')
            tiny_mask = tiny.detect(str(before), str(after))
            Image.fromarray(tiny_mask).save(out / 'original_tinycd_cpu.png')
            report.update({'device': 'cpu', 'tinycd_building_pixels': int(tiny_mask.sum()), 'status': 'reference_recorded'})
            target = out / 'original_tinycd_cpu_reference.json'
        elif not args.compare:
            if not torch.cuda.is_available():
                raise RuntimeError('Original MCI reference requires CUDA')
            from evaluation.mci_adapter import MCI, preprocess_image
            mci = MCI(device='cuda')
            with torch.inference_mode():
                logits = mci.model(preprocess_image(before).cuda(), preprocess_image(after).cuda()).cpu().numpy()
            classes = np.argmax(logits, axis=1)[0]
            Image.fromarray((classes == 1).astype(np.uint8)).save(out / 'original_mci_road.png')
            np.save(out / 'original_mci_logits.npy', logits)
            del mci
            torch.cuda.empty_cache()
            sys.path.insert(0, str(ROOT / 'algorithms/tinycd'))
            from inference import TinyCD
            tiny = TinyCD(ROOT / 'algorithms/tinycd/pretrained_models/levir_best.pth', 'cuda')
            tiny_mask = tiny.detect(str(before), str(after))
            Image.fromarray(tiny_mask).save(out / 'original_tinycd.png')
            report.update({'mci_road_pixels': int(np.count_nonzero(classes == 1)),
                           'tinycd_building_pixels': int(tiny_mask.sum()), 'status': 'reference_recorded'})
            target = out / 'original_reference.json'
        else:
            if args.compare == 'tinycd':
                from mcp_services.tinycd.backend import BuildingDetector
                detector = BuildingDetector(ROOT / 'algorithms/tinycd/pretrained_models/levir_best.pth', args.device)
                result = detector.detect(before, after)
                reference_path = out / ('original_tinycd_cpu.png' if args.device == 'cpu' else 'original_tinycd.png')
            else:
                from mcp_services.mci_road.backend import RoadDetector, road_mask_from_logits
                detector = RoadDetector(ROOT / 'Multi_change/models_ckpt/MCI_model.pth', args.device)
                logits = detector.predict_logits(before, after)
                result = road_mask_from_logits(logits)
                reference_logits = np.load(out / 'original_mci_logits.npy')
                current_logits = logits.detach().cpu().numpy()
                report['logits_max_absolute_difference'] = float(np.max(np.abs(current_logits - reference_logits)))
                report['logits_mean_absolute_difference'] = float(np.mean(np.abs(current_logits - reference_logits)))
                report['all_three_class_argmax_mismatch_pixels'] = int(np.count_nonzero(np.argmax(current_logits, axis=1) != np.argmax(reference_logits, axis=1)))
                report['cpu_vs_original_cuda_allclose'] = bool(np.allclose(current_logits, reference_logits, rtol=1e-3, atol=1e-4))
                reference_path = out / 'original_mci_road.png'
            original = np.asarray(Image.open(reference_path))
            report['mismatch_pixels'] = int(np.count_nonzero(result != original))
            report['comparison_reference_device'] = 'cpu' if args.compare == 'tinycd' and args.device == 'cpu' else 'cuda'
            report['foreground_pixels'] = int(result.sum())
            report['status'] = 'passed' if report['mismatch_pixels'] == 0 else ('numerically_close' if report.get('cpu_vs_original_cuda_allclose') else 'different')
            if args.compare == 'mci_road' and args.device == 'cpu':
                report['status'] = 'cross_device_difference' if report['mismatch_pixels'] else 'mask_exact'
                report['validation_scope'] = 'CPU execution against a CUDA-only original reference; measured differences are reported, not asserted to be exact equivalence'
            report['mask_agreement_fraction'] = 1 - report['mismatch_pixels'] / result.size
            report['provenance'] = detector.provenance()
            Image.fromarray(result).save(out / f'{args.compare}_{args.device}.png')
            target = out / f'{args.compare}_{args.device}.json'
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'report': str(target), 'status': report['status'], 'mismatch_pixels': report.get('mismatch_pixels')}))
    return 1 if report['status'] == 'different' else 0


if __name__ == '__main__':
    raise SystemExit(main())
