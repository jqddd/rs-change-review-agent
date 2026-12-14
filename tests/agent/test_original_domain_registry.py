"""Prevent incomplete, stale or test-only benchmark evidence becoming routing data."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import build_dataset_model_registry as registry


class OriginalDomainRegistryTests(unittest.TestCase):
    def setUp(self):
        parent = Path(__file__).resolve().parents[2] / 'work/mcp-temp'
        parent.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        patched = patch.object(registry, 'ROOT', self.root)
        patched.start()
        self.addCleanup(patched.stop)
        self.addCleanup(registry.fingerprint.cache_clear)
        self.out = self.root / 'reports/official-baselines-20261208/full-v1'
        self.out.mkdir(parents=True)
        self.models = {'R001': {'model_id': 'R001', 'checkpoint_id': 'R001:weight',
                                 'checkpoint_files': [{'sha256': 'weight'}]}}

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')
        registry.fingerprint.cache_clear()

    def fixture(self):
        study = {'profiles': {'tinycd': {'model_id': 'R001', 'protocol': 'native256',
                                        'independence_limit': 'selection history unknown'}}}
        self.write(self.out / 'study.json', study)
        digest = registry.fingerprint(self.out / 'study.json')
        scores = {'official_test/levir': {'f1': .9, 'image_count': 1},
                  'external/s2looking': {'f1': .1, 'image_count': 1}}
        self.data = {'identity': {'study_sha256': digest, 'weights': [{'sha256': 'weight'}],
                                  'implementation_files': {}, 'precision_flags': {}},
                     'scores': scores, 'sample_counts': {k: 1 for k in scores}, 'load_seconds': 2}
        self.write(self.out / 'tinycd/summary.json', self.data)
        self.write(self.out / 'tinycd/rows.json', [
            {'phase': 'official_test', 'dataset_id': 'levir', 'inference_seconds': .1},
            {'phase': 'external', 'dataset_id': 's2looking', 'inference_seconds': .2}])
        self.write(self.out / 'summary.json', {'study_sha256': digest, 'profiles': {'tinycd': self.data}})
        self.write(self.out.parent / 'protocol_audit.json', {'scope': 'fixture'})
        self.validation = {'passed': True, 'study_sha256': digest, 'profiles': {'tinycd': {
            'summary_sha256': registry.fingerprint(self.out / 'tinycd/summary.json'),
            'rows_sha256': registry.fingerprint(self.out / 'tinycd/rows.json')}}}
        self.write(self.out / 'validation.json', self.validation)

    def test_progress_artifact_alone_cannot_publish_scores(self):
        self.write(self.out / 'validation-progress.json', {'completed_profiles_passed': True})
        self.assertEqual(registry.original_domain_evaluations(self.models), [])

    def test_failed_or_mismatched_audit_cannot_publish_scores(self):
        self.fixture()
        self.validation['study_sha256'] = 'another-study'
        self.write(self.out / 'validation.json', self.validation)
        with self.assertRaisesRegex(ValueError, 'incomplete or has changed'):
            registry.original_domain_evaluations(self.models)
        self.validation['passed'] = False
        self.write(self.out / 'validation.json', self.validation)
        with self.assertRaisesRegex(ValueError, 'incomplete or has changed'):
            registry.original_domain_evaluations(self.models)

    def test_summary_changed_after_audit_is_rejected_even_when_consolidated(self):
        self.fixture()
        self.data['scores']['external/s2looking']['f1'] = .99
        self.write(self.out / 'tinycd/summary.json', self.data)
        consolidated = json.loads((self.out / 'summary.json').read_text())
        consolidated['profiles']['tinycd'] = self.data
        self.write(self.out / 'summary.json', consolidated)
        with self.assertRaisesRegex(ValueError, 'scores changed after validation'):
            registry.original_domain_evaluations(self.models)

    def test_per_sample_cost_or_score_records_changed_after_audit_are_rejected(self):
        self.fixture()
        self.write(self.out / 'tinycd/rows.json', [])
        with self.assertRaisesRegex(ValueError, 'scores changed after validation'):
            registry.original_domain_evaluations(self.models)

    def test_native_and_reused_external_scores_remain_distinct_and_ineligible(self):
        self.fixture()
        rows = registry.original_domain_evaluations(self.models)
        self.assertEqual(len(rows), 2)
        native = next(r for r in rows if r['dataset_id'] == 'levir')
        external = next(r for r in rows if r['dataset_id'] == 's2looking')
        self.assertEqual(native['subset_role'], 'original_domain_test')
        self.assertEqual(external['subset_role'], 'external_revalidation')
        self.assertTrue(all(not r['eligible_for_routing'] and r['weight_binding'] == 'exact_hash' for r in rows))
        self.assertIn('not fresh blind', external['protocol']['external_scope'])
        self.assertEqual(native['cost']['inference_seconds'], .1)
        self.assertEqual(external['cost']['inference_seconds'], .2)


if __name__ == '__main__':
    unittest.main()
