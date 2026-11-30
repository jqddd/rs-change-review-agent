"""Task-specific semantic output checks, independent from expensive model inference."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
from mcp.server.fastmcp.exceptions import ToolError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mcp_services.common import InferenceService


class SemanticContractTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / 'work/mcp-temp'
        base.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.before, self.after = self.root / 'A.png', self.root / 'B.png'
        for path in (self.before, self.after):
            Image.new('RGB', (512, 512)).save(path)
        weight = self.root / 'weight.bin'
        weight.write_bytes(b'unit-test-only, not model weights')
        labels = {'0': 'unchanged_or_unassigned', '1': 'ground', '2': 'tree', '3': 'low_vegetation',
                  '4': 'water', '5': 'building', '6': 'sports_field'}

        class Backend:
            device = 'cpu'

            def __init__(self, path, device):
                self.weight_path = path

            def detect(self, a, b):
                change = np.zeros((512, 512), dtype=np.uint8)
                first, second = change.copy(), change.copy()
                change[5:7, 9:12] = 1
                first[5:7, 9:12] = 2
                second[5:7, 9:12] = 5
                second[5, 9] = 2  # One within-class changed pixel, kept explicitly.
                return {'mask': change, 'semantic_before': first, 'semantic_after': second}

            def provenance(self):
                return {'test_only': True}

        self.service = InferenceService(algorithm='SemanticTest', task='semantic_landcover_change',
            weight_path=weight, backend_factory=Backend, input_size=(512, 512),
            training_dataset='SECOND', semantic_labels=labels)

    def run_service(self):
        return self.service.run(str(self.before), str(self.after), str(self.root / 'out'))

    def test_semantic_masks_transitions_scope_and_pixel_totals(self):
        result = self.run_service()
        self.assertEqual(result.diagnostics['changed_pixels'], 6)
        self.assertEqual(result.diagnostics['same_class_changed_pixels'], 1)
        transitions = result.diagnostics['transitions']
        self.assertEqual(sum(item['pixels'] for item in transitions), 6)
        self.assertEqual([(item['before_class'], item['after_class'], item['pixels']) for item in transitions], [(2, 2, 1), (2, 5, 5)])
        artifacts = {item['kind']: item for item in result.artifacts}
        for name in ('semantic_before', 'semantic_after', 'transition_label'):
            with Image.open(artifacts[name]['path']) as image:
                values = np.asarray(image)
                self.assertEqual(image.size, (512, 512))
                self.assertEqual(int(values[0, 0]), 0)
                self.assertGreater(int(values[5, 9]), 0)
        with Image.open(artifacts['transition_label']['path']) as image:
            values = np.asarray(image)
            self.assertEqual(int(values[5, 9]), 2 * 256 + 2)
            self.assertEqual(int(values[5, 10]), 2 * 256 + 5)

    def test_256_image_rejected_for_native_512_model(self):
        Image.new('RGB', (256, 256)).save(self.before)
        with self.assertRaises(ToolError):
            self.run_service()
        self.assertIsNone(self.service.backend)
        self.assertFalse((self.root / 'out').exists())

    def test_undeclared_semantic_label_rejected_before_writing(self):
        backend = self.service.backend_factory(self.service.weight_path, 'cpu')
        prediction = backend.detect(self.before, self.after)
        prediction['semantic_after'][5, 9] = 7
        backend.detect = lambda a, b: prediction
        self.service.backend = backend
        with self.assertRaises(ToolError):
            self.run_service()
        self.assertFalse((self.root / 'out').exists())

    def test_ungated_semantics_rejected_instead_of_misleading_transitions(self):
        backend = self.service.backend_factory(self.service.weight_path, 'cpu')
        prediction = backend.detect(self.before, self.after)
        prediction['semantic_before'][0, 0] = 2
        backend.detect = lambda a, b: prediction
        self.service.backend = backend
        with self.assertRaises(ToolError):
            self.run_service()

    def test_changed_but_unassigned_semantics_are_kept_without_fabricating_transition(self):
        backend = self.service.backend_factory(self.service.weight_path, 'cpu')
        prediction = backend.detect(self.before, self.after)
        prediction['semantic_before'][5, 9] = 0
        backend.detect = lambda a, b: prediction
        self.service.backend = backend
        result = self.run_service()
        self.assertEqual(result.diagnostics['changed_pixels'], 6)
        self.assertEqual(result.diagnostics['semantic_unassigned_changed_pixels'], 1)
        self.assertEqual(sum(item['pixels'] for item in result.diagnostics['transitions']), 5)
        self.assertEqual(result.diagnostics['same_class_changed_pixels'], 0)
        path = next(item['path'] for item in result.artifacts if item['kind'] == 'transition_label')
        with Image.open(path) as image:
            self.assertEqual(np.asarray(image)[5, 9], 0)


if __name__ == '__main__':
    unittest.main()
