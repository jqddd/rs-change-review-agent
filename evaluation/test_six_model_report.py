"""Small CPU fixtures for six-model verification and directional diagnostics."""
import copy
import itertools
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from . import analyze, core
from .six_model_report import (CORRECTIONS, LABELS, MODELS, MCI_WEIGHT_SHA256, TRANSFORMS,
                                render_charts, render_report, mci_detail,
                                verified_suite, verify_cost, verify_cost_window,
                                verify_semantics, verify_suite_identity, verify_caption_cost)
from .write_six_canvas import canvas_data


class SixModelReportTests(unittest.TestCase):
    def fixture(self):
        label = np.zeros((256, 256), np.uint8)
        label[0, :2] = 255
        label[0, 2] = 128
        base = np.zeros((256, 256), bool)
        base[0, (0, 2)] = True
        candidate = np.zeros_like(base)
        candidate[0, (1, 2, 3)] = True
        info = dict(index=0, name='positive.png', group='building_positive',
                    building_pixels=2, road_pixels=1, building_size_group='small_le_1pct')
        return info, base, candidate, label

    def cost_fixture(self, model='mci'):
        protocol = dict(suites=dict(stress=dict(clean_reference_names=[f'tile{i}.png' for i in range(60)])))
        identity = dict(model=model, environment=dict(gpu='fixture', tf32=False),
                        model_source_sha256={'inference.py': 'source'}, suite='clean')
        record = dict(identity=identity)
        cost = dict(model=model, protocol_sha256=core.digest_json(protocol),
                    accuracy_identity_sha256=core.digest_json(identity), pairs=60,
                    all_masks_equal_full_pass=True, profile='mci_original_full_resident' if model == 'mci' else None, source_sha256=identity['model_source_sha256'],
                    environment=copy.deepcopy(identity['environment']), mean_ms=10., median_ms=10.,
                    p95_ms=10., max_ms=10., load_seconds=1., peak_allocated_mib=20., peak_reserved_mib=30.,
                    rows=[dict(name=n, elapsed_seconds=.01, matches_full_pass=True)
                          for n in protocol['suites']['stress']['clean_reference_names']])
        return protocol, record, cost

    def caption_fixture(self):
        protocol, record, _ = self.cost_fixture('mci')
        identity = record['identity']
        identity['weights'] = [{'sha256': MCI_WEIGHT_SHA256}]
        record['predictions_sha256'] = 'fixture-mask-archive'
        cost = dict(model='mci', profile='mci_original_full_resident',
                    protocol_sha256=core.digest_json(protocol), accuracy_identity_sha256=core.digest_json(identity),
                    environment=copy.deepcopy(identity['environment']), source_sha256=identity['model_source_sha256'],
                    weights=identity['weights'], pairs=60, primary_detect_all_masks_equal_full_pass=True,
                    accuracy_predictions_sha256='fixture-mask-archive', main_detection_audit_sha256='fixture-main-audit',
                    started_utc='2026-11-23T01:00:00+00:00', finished_utc='2026-11-23T01:01:00+00:00',
                    peak_allocated_mib=20., peak_reserved_mib=30., load_seconds=1.,
                    rows=[dict(name=n, detect_seconds=.01, caption_seconds=.02, sequential_total_seconds=.031,
                               caption='a building appears', matches_full_pass=True)
                          for n in protocol['suites']['stress']['clean_reference_names']],
                    summary={key: dict(mean_ms=value, median_ms=value, p95_ms=value, max_ms=value)
                             for key, value in [('detect', 10.), ('caption', 20.), ('sequential_total', 31.)]})
        return protocol, record, cost

    def test_six_models_leave_frozen_globals_unchanged(self):
        self.assertEqual(len(MODELS), 6)
        self.assertEqual(len(list(itertools.combinations(MODELS, 2))), 15)
        self.assertEqual(MODELS[-1], 'mci')
        self.assertEqual(LABELS['mci'], 'MCI')
        self.assertEqual(core.MODEL_NAMES, ('ddpm_cd', 'changeformer', 'bit', 'tinycd'))
        self.assertEqual(analyze.MODEL_NAMES, core.MODEL_NAMES)
        self.assertNotIn('mci', analyze.LABELS)

    def test_semantics_rejects_road_fp_metadata_and_per_image_metrics(self):
        info, mask, _, label = self.fixture()
        row = core.score_prediction(mask, label, info, .01)
        verify_semantics([row], mask[None], label[None], [info])
        for key, value in [('road_fp_pixels', 0), ('background_fp_pixels', 1),
                           ('group', 'road_only'), ('building_pixels', 3), ('iou', .9)]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'Recomputed'):
                verify_semantics([dict(row, **{key: value})], mask[None], label[None], [info])
        with self.assertRaisesRegex(ValueError, 'length'):
            verify_semantics([], mask[None], label[None], [info])

    def test_saved_outputs_roundtrip_and_hash_tamper_rejection(self):
        info, mask, _, label = self.fixture()
        protocol = {'suites': {'clean': {'pairs': 1}}}
        identity = dict(model='mci', suite='clean', protocol_sha256=core.digest_json(protocol),
                        deployment={'profile': 'mci_original_full_resident'}, weights=[{'sha256': MCI_WEIGHT_SHA256}])
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temp:
            base = Path(temp)
            directory = base / 'clean/mci'
            directory.mkdir(parents=True)
            core.write_json(directory / 'identity.json', identity)
            core.write_json(directory / 'protocol.json', protocol)
            core.finalize(directory, identity, protocol,
                          [core.score_prediction(mask, label, info, .01)], [mask], [])
            _, rows, masks = verified_suite(base, 'clean', 'mci', protocol, [info], label[None])
            self.assertEqual(rows[0]['fp'], 1)
            np.testing.assert_array_equal(masks, mask[None])
            with (directory / 'per_image.csv').open('a', encoding='utf-8') as stream:
                stream.write('tampered')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                verified_suite(base, 'clean', 'mci', protocol, [info], label[None])

    def test_saved_identity_and_protocol_must_agree_with_record(self):
        info, mask, _, label = self.fixture()
        protocol = {'suites': {'clean': {'pairs': 1}}}
        identity = dict(model='mci', suite='clean', protocol_sha256=core.digest_json(protocol),
                        deployment={'profile': 'mci_original_full_resident'}, weights=[{'sha256': MCI_WEIGHT_SHA256}])
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temp:
            base = Path(temp)
            directory = base / 'clean/mci'
            directory.mkdir(parents=True)
            core.write_json(directory / 'identity.json', dict(identity, checkpoint='changed'))
            core.write_json(directory / 'protocol.json', protocol)
            core.finalize(directory, identity, protocol,
                          [core.score_prediction(mask, label, info, .01)], [mask], [])
            with self.assertRaisesRegex(ValueError, 'identity.json differs'):
                verified_suite(base, 'clean', 'mci', protocol, [info], label[None])

    def test_clean_and_stress_must_use_identical_profile(self):
        identity = dict(model='mci', suite='clean', weights=['c16'], environment={'tf32': False})
        stress = dict(identity, suite='stress')
        verify_suite_identity({'identity': identity}, {'identity': stress})
        with self.assertRaisesRegex(ValueError, 'profile differs'):
            verify_suite_identity({'identity': identity}, {'identity': dict(stress, weights=['c32'])})

    def test_mci_profile_and_checkpoint_cannot_silently_change(self):
        info, mask, _, label = self.fixture()
        protocol = {'suites': {'clean': {'pairs': 1}}}
        identity = dict(model='mci', suite='clean', protocol_sha256=core.digest_json(protocol),
                        deployment={'profile': 'mci_original_full_resident'}, weights=[{'sha256': MCI_WEIGHT_SHA256}])
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temp:
            base = Path(temp)
            directory = base / 'clean/mci'
            directory.mkdir(parents=True)
            core.write_json(directory / 'protocol.json', protocol)
            for key, value in [('deployment', {'profile': 'detection_only'}), ('weights', [{'sha256': 'other'}])]:
                bad = dict(identity, **{key: value})
                core.write_json(directory / 'identity.json', bad)
                core.finalize(directory, bad, protocol, [core.score_prediction(mask, label, info, .01)], [mask], [])
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'fixed original MCI'):
                    verified_suite(base, 'clean', 'mci', protocol, [info], label[None])

    def test_canvas_rejects_wrong_mci_deployment_before_rendering(self):
        with self.assertRaisesRegex(ValueError, 'original full-resident'):
            canvas_data({'mci_deployment': {'profile': 'detection_only'}})

    def test_caption_appendix_is_bound_to_accuracy_and_recomputes_actual_calls(self):
        protocol, record, cost = self.caption_fixture()
        self.assertEqual(verify_caption_cost(cost, record, protocol, 'fixture-main-audit')['caption']['mean_ms'], 20.)
        mutations = [lambda c: c.update(profile='other'),
                     lambda c: c.update(accuracy_identity_sha256='other'),
                     lambda c: c['environment'].update(tf32=True),
                     lambda c: c.update(weights=[]),
                     lambda c: c.update(accuracy_predictions_sha256='different'),
                     lambda c: c.update(main_detection_audit_sha256='different'),
                     lambda c: c['rows'].reverse(),
                     lambda c: c['rows'][0].update(caption=5),
                     lambda c: c['rows'][0].update(caption_seconds=float('nan')),
                     lambda c: c['summary']['sequential_total'].update(mean_ms=30.),
                     lambda c: c['rows'][0].update(matches_full_pass=False)]
        for index, mutate in enumerate(mutations):
            changed = copy.deepcopy(cost)
            mutate(changed)
            with self.subTest(mutation=index), self.assertRaises(ValueError):
                verify_caption_cost(changed, record, protocol, 'fixture-main-audit')
        too_short = copy.deepcopy(cost)
        for row in too_short['rows']:
            row['sequential_total_seconds'] = .025
        too_short['summary']['sequential_total'] = dict(mean_ms=25., median_ms=25., p95_ms=25., max_ms=25.)
        with self.assertRaisesRegex(ValueError, 'shorter'):
            verify_caption_cost(too_short, record, protocol)

    def test_cost_checks_raw_order_statistics_source_and_environment(self):
        protocol, record, cost = self.cost_fixture()
        self.assertAlmostEqual(verify_cost(cost, record, protocol)['mean_ms'], 10.)
        mutations = [lambda c: c.update(mean_ms=2.),
                     lambda c: c['rows'].reverse(),
                     lambda c: c['rows'][0].update(matches_full_pass=False),
                     lambda c: c['rows'][0].update(elapsed_seconds=float('nan')),
                     lambda c: c['environment'].update(tf32=True),
                     lambda c: c.update(source_sha256={}),
                     lambda c: c.update(accuracy_identity_sha256='other')]
        for index, mutate in enumerate(mutations):
            changed = copy.deepcopy(cost)
            mutate(changed)
            with self.subTest(mutation=index), self.assertRaises(ValueError):
                verify_cost(changed, record, protocol)

    def test_fresh_costs_must_be_six_same_day_serial_runs(self):
        costs = {}
        for i, model in enumerate(MODELS):
            _, _, cost = self.cost_fixture(model)
            cost.update(started_utc=f'2026-11-23T01:{i*2:02d}:00+00:00',
                        finished_utc=f'2026-11-23T01:{i*2+1:02d}:00+00:00', audit_id='fresh-five')
            costs[model] = cost
        window = verify_cost_window(costs)
        self.assertEqual(window['models_in_measured_order'], list(MODELS))
        self.assertEqual(window['local_date'], '2026-11-23')
        for field, value in [('started_utc', '2026-11-22T01:00:00+00:00'),
                             ('started_utc', '2026-11-23T01:00:30+00:00'),
                             ('audit_id', 'old-four'), ('environment', {'gpu': 'different'})]:
            changed = copy.deepcopy(costs)
            changed['mci'][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                verify_cost_window(changed)
        with self.assertRaisesRegex(ValueError, 'six'):
            verify_cost_window({m: c for m, c in costs.items() if m != 'mci'})

    def test_mci_directions_and_fusions_have_hand_computable_counts(self):
        info, a, b, label = self.fixture()
        rows_a = [core.score_prediction(a, label, info, .01)]
        rows_b = [core.score_prediction(b, label, info, .02)]
        pair, _ = analyze.pair_diagnostics('tinycd', 'mci', a[None], b[None], label[None] == 255, rows_a, rows_b)
        detail, image_rows = mci_detail('tinycd', a[None], b[None], label[None] == 255,
                                          rows_a, rows_b, [info], pair,
                                          {'tinycd': {'mean_ms': 10.}, 'mci': {'mean_ms': 20.}})
        self.assertEqual([detail[k] for k in CORRECTIONS], [1, 1, 1, 0])
        self.assertEqual(detail['shared_fn_pixels'], 0)
        self.assertEqual(detail['shared_fp_pixels'], 1)
        self.assertEqual(detail['summed_audit_mean_ms'], 30.)
        positive = detail['by_group']['building_positive']
        self.assertEqual(positive['fixed_union_diagnostic']['tp'], 2)
        self.assertEqual(positive['fixed_union_diagnostic']['fp'], 2)
        self.assertEqual(positive['fixed_union_diagnostic']['fn'], 0)
        self.assertEqual(positive['fixed_union_diagnostic']['iou'], .5)
        self.assertEqual(positive['fixed_intersection_diagnostic']['tp'], 0)
        self.assertEqual(positive['fixed_intersection_diagnostic']['fp'], 1)
        self.assertEqual(positive['fixed_intersection_diagnostic']['fn'], 2)
        self.assertEqual(positive['fixed_intersection_diagnostic']['iou'], 0.)
        self.assertEqual(detail['by_building_size']['small_le_1pct']['image_count'], 1)
        self.assertEqual(image_rows[0]['name'], 'positive.png')
        self.assertEqual(detail['by_group']['road_only']['image_count'], 0)

    def test_five_model_html_and_all_four_charts_render_on_small_fixtures(self):
        info, a, b, label = self.fixture()
        negative = dict(info, index=1, name='negative.png', group='no_annotated_change',
                        building_pixels=0, road_pixels=0, building_size_group='none')
        empty = np.zeros_like(a)
        infos, labels = [info, negative], np.stack([label, np.zeros_like(label)])
        masks = {m: np.stack([b if m == 'mci' else a, empty]) for m in MODELS}
        rows = {m: [core.score_prediction(p, y, item, .01)
                    for p, y, item in zip(masks[m], labels, infos)] for m in MODELS}
        records = {m: {'summary': core.summarize(rows[m])} for m in MODELS}
        clean, stress = [], []
        for model in MODELS:
            s = records[model]['summary']
            clean.append(dict(s, model=model, mean_ms=10., p95_ms=10., median_ms=10., cost_max_ms=10.,
                              cost_pairs=60, peak_allocated_mib=20., peak_reserved_mib=30.,
                              cost_peak_allocated_mib=20., cost_peak_reserved_mib=30., cost_load_seconds=1.,
                              full_pass_mean_ms=10., full_pass_median_ms=10., full_pass_p95_ms=10., full_pass_max_ms=10.,
                              no_building_any_fp_images=0, no_building_images=1, no_building_fp_pixel_rate=0.))
            for transform in TRANSFORMS:
                stress.append(dict(model=model, transform=transform, image_count=60, clean_matched_iou=s['iou'],
                                   iou=s['iou'], f1=s['f1'], iou_delta_pp=0.))
        costs = {m: {'mean_ms': 10.} for m in MODELS}
        pairs, details = [], []
        for a_name, b_name in itertools.combinations(MODELS, 2):
            pair, _ = analyze.pair_diagnostics(a_name, b_name, masks[a_name], masks[b_name],
                                               labels == 255, rows[a_name], rows[b_name])
            pairs.append(pair)
            if b_name == 'mci':
                detail, _ = mci_detail(a_name, masks[a_name], masks[b_name], labels == 255,
                                          rows[a_name], rows[b_name], infos, pair, costs)
                details.append(detail)
        results = dict(clean=clean, stress=stress, pair_diagnostics=pairs, mci_complementarity=details,
                       cost_audit_window=dict(started_utc='2026-11-23T01:00:00+00:00',
                                              finished_utc='2026-11-23T02:00:00+00:00', local_date='2026-11-23'),
                       limitations=['Not an Agent gain experiment'], raw_result_bases={m: 'fixture' for m in MODELS},
                       cost_base='fixture')
        results['mci_caption_cost'] = {'measurement': self.caption_fixture()[2]}
        page = render_report(results, records)
        for display in LABELS.values():
            self.assertIn(display, page)
        self.assertIn('全部十五对', page)
        self.assertIn('成本分布不等于完整1929', page)
        self.assertIn('MCI补基线FN', page)
        self.assertIn('三类 logits', page)
        self.assertIn('decoder.sample', page)
        self.assertIn('额外942', page)
        self.assertIn('附录：MCI 变化描述', page)
        self.assertIn('共享特征优化', page)
        self.assertNotIn('<h1>四模型', page)
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temp:
            out = Path(temp)
            render_charts(out, clean, stress, pairs, details)
            expected = {'clean_comparison.png', 'stress_comparison.png',
                        'mci_complementarity.png', 'pair_fusion_diagnostics.png'}
            self.assertEqual({p.name for p in out.iterdir()}, expected)
            for name in expected:
                with Image.open(out / name) as image:
                    self.assertGreater(image.width, image.height)
                    image.verify()


if __name__ == '__main__':
    unittest.main()
