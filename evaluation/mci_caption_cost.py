"""Separate MCI caption/sequential-tool cost appendix; not a detection ranking."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import torch

from .core import ROOT, digest_json, read_json, sha256_file, validate_prediction, write_json
from .mci_adapter import MCI, PROFILE, preprocess_image, source_record_mci
from .mci_worker import configure_torch, ensure_eval_fp32, environment_record, image_path, load_prepared
from .six_model_benchmark import FROZEN_PROTOCOL_SHA, WEIGHTS, verify_accuracy


def caption_from_sequence(sequence, word_vocab):
    """Preserve predict.py special-token filtering, key order and trailing spaces."""
    excluded = {word_vocab['<START>'], word_vocab['<END>'], word_vocab['<NULL>']}
    words = list(word_vocab.keys())
    caption = ""
    for index in sequence:
        if index not in excluded:
            caption += words[index] + " "
    return caption


@torch.inference_mode()
def generate_caption(detector, path_a, path_b):
    """Original generate_change_caption path without diagnostic stdout."""
    image_a = preprocess_image(path_a).to(detector.device)
    image_b = preprocess_image(path_b).to(detector.device)
    feat_a, feat_b = detector.model.encoder(image_a, image_b)
    feat_a, feat_b, _ = detector.model.encoder_trans(feat_a, feat_b)
    sequence = detector.model.decoder.sample(feat_a, feat_b, k=1)
    return caption_from_sequence(sequence, detector.word_vocab)


def timing_summary(seconds):
    values = np.asarray(seconds, np.float64) * 1000
    if values.size != 60 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Expected 60 finite nonnegative timing values")
    return dict(mean_ms=float(values.mean()), median_ms=float(np.median(values)),
                p95_ms=float(np.percentile(values, 95)), max_ms=float(values.max()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=ROOT / 'work/mci-unified-eval-20261123')
    args = parser.parse_args(argv)
    base = args.base.resolve()
    target = base / 'mci_caption_cost.json'
    if target.exists():
        raise ValueError("Never overwrite a measured caption cost appendix; choose a new base")
    # This appendix follows, and does not replace or overwrite, the six-model audit.
    for model in ('ddpm_cd', 'changeformer', 'bit', 'tinycd', 'snunet', 'mci'):
        if not (base / 'benchmark' / (model + '.json')).is_file():
            raise ValueError("Complete the serial six-model detection audit before this appendix")
    protocol, manifest = load_prepared(base / 'prepared', 'clean')
    if digest_json(protocol) != FROZEN_PROTOCOL_SHA:
        raise ValueError("Frozen evaluation protocol changed")
    names = protocol['suites']['stress']['clean_reference_names']
    selected = set(names)
    infos = [row for row in manifest['images'] if row['name'] in selected]
    if len(infos) != 60 or [row['name'] for row in infos] != names:
        raise ValueError("Caption appendix must use the same 60 clean pairs in original order")
    directory = base / 'clean/mci'
    accuracy = read_json(directory / 'metrics.json')
    weight_paths = [ROOT / path for path in WEIGHTS['mci']]
    verify_accuracy(accuracy, 'mci', FROZEN_PROTOCOL_SHA, weight_paths, directory)
    identity = accuracy['identity']
    main_cost = read_json(base / 'benchmark/mci.json')
    if (main_cost['accuracy_identity_sha256'] != digest_json(identity)
            or main_cost['protocol_sha256'] != FROZEN_PROTOCOL_SHA
            or main_cost['profile'] != PROFILE):
        raise ValueError("MCI main detection cost is not bound to the same accuracy identity")
    with np.load(directory / 'predictions.npz', allow_pickle=False) as archive:
        if (archive['protocol_sha256'].item() != FROZEN_PROTOCOL_SHA
                or archive['identity_sha256'].item() != digest_json(identity)):
            raise ValueError("Accuracy mask archive has a different identity")
        all_names = archive['names'].tolist()
        all_masks = archive['masks']
        reference = {name: all_masks[all_names.index(name)].copy() for name in names}
        del all_masks
    configure_torch()
    environment = environment_record(torch)
    if digest_json(environment) != digest_json(identity['environment']):
        raise ValueError("Caption appendix runtime differs from MCI accuracy runtime")
    started_load = time.perf_counter()
    detector = MCI(*weight_paths, device='cuda')
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started_load
    ensure_eval_fp32(detector)
    first = [str(image_path(manifest, infos[0], kind)) for kind in ('A', 'B')]
    for _ in range(3):
        validate_prediction(detector.detect(*first))
        generate_caption(detector, *first)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = datetime.now(timezone.utc).isoformat()
    rows = []
    for info in infos:
        paths = [str(image_path(manifest, info, kind)) for kind in ('A', 'B')]
        torch.cuda.synchronize()
        sequence_start = time.perf_counter()
        detect_start = time.perf_counter()
        raw = detector.detect(*paths)
        torch.cuda.synchronize()
        detect_end = time.perf_counter()
        caption_start = time.perf_counter()
        caption = generate_caption(detector, *paths)
        torch.cuda.synchronize()
        sequence_end = time.perf_counter()
        mask = validate_prediction(raw)
        if not np.array_equal(mask, reference[info['name']]):
            raise ValueError("Appendix detection mask differs from full pass: " + info['name'])
        rows.append(dict(name=info['name'], detect_seconds=detect_end - detect_start,
                         caption_seconds=sequence_end - caption_start,
                         sequential_total_seconds=sequence_end - sequence_start,
                         caption=caption, matches_full_pass=True))
    summary = {key: timing_summary([row[field] for row in rows]) for key, field in
               (('detect', 'detect_seconds'), ('caption', 'caption_seconds'),
                ('sequential_total', 'sequential_total_seconds'))}
    record = dict(schema_version=1, model='mci', profile=PROFILE, pairs=60,
                  protocol_sha256=FROZEN_PROTOCOL_SHA, accuracy_identity_sha256=digest_json(identity),
                  environment=environment, source_sha256=source_record_mci(), weights=identity['weights'],
                  evaluation_source_sha256={name: sha256_file(ROOT / 'evaluation' / name) for name in
                     ('mci_caption_cost.py', 'mci_adapter.py', 'mci_worker.py', 'six_model_benchmark.py', 'core.py')},
                  main_detection_audit_sha256=sha256_file(base / 'benchmark/mci.json'),
                  accuracy_predictions_sha256=accuracy['predictions_sha256'],
                  started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(),
                  selection='Same predeclared stratified clean60, original order; 3 paired warmups; one serial pass; no latency filtering',
                  rows=rows, summary=summary, load_seconds=load_seconds,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                  model_configuration=detector.configuration,
                  primary_detect_all_masks_equal_full_pass=True,
                  interpretation='Separate appendix: detect followed by caption as two independent tool-equivalent calls, encoding the same pair twice. Sequential total is measured, not a sum estimate. No shared-feature optimization, mask writing, stdout per caption, LLM or caption quality metrics. Input validation is retained. This mixed workload does not replace the common six-model detection ranking.')
    write_json(target, record)
    print('MCI CAPTION APPENDIX ' + str(target), flush=True)
    print('MEAN MS ' + str({key: value['mean_ms'] for key, value in summary.items()}), flush=True)
    return record


if __name__ == '__main__':
    main()
