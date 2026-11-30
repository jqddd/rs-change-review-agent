"""Meaningful contract tests without network downloads or large weights."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
from mcp.server.fastmcp.exceptions import ToolError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mcp_services.common import InferenceService, sha256


class FakeBackend:
    device = 'cpu'

    def __init__(self, weight_path, device):
        self.weight_path = weight_path

    def detect(self, before, after):
        mask = np.zeros((256, 256), dtype=np.uint8)
        mask[2:6, 3:8] = 1
        return mask

    def provenance(self):
        return {'test_only': True}


class ContractTests(unittest.TestCase):
    def setUp(self):
        temp_root = ROOT / 'work' / 'mcp-temp'
        temp_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=temp_root)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.before = self.root / 'A.png'
        self.after = self.root / 'B.png'
        Image.new('RGB', (256, 256)).save(self.before)
        Image.new('RGB', (256, 256), 'white').save(self.after)
        self.weight = self.root / 'weight.bin'
        self.weight.write_bytes(b'fake weight only for contract unit test')
        self.loads = []

        def factory(weight_path, device):
            self.loads.append((weight_path, device))
            return FakeBackend(weight_path, device)

        self.service = InferenceService(algorithm='Test', task='building_change',
            weight_path=self.weight, backend_factory=factory)

    def run_service(self, before=None, after=None, output=None):
        return self.service.run(str(before or self.before), str(after or self.after), str(output or self.root / 'out'))

    def test_invalid_channels_do_not_load_or_write(self):
        Image.new('L', (256, 256)).save(self.before)
        with self.assertRaises(ToolError):
            self.run_service()
        self.assertEqual(self.loads, [])
        self.assertFalse((self.root / 'out').exists())

    def test_wrong_size_is_rejected_without_resize(self):
        Image.new('RGB', (512, 512)).save(self.after)
        with self.assertRaises(ToolError):
            self.run_service()
        self.assertEqual(self.loads, [])

    def test_relative_path_rejected(self):
        with self.assertRaises(ToolError):
            self.service.run('A.png', str(self.after), str(self.root / 'out'))

    def test_missing_weight_fails_before_backend(self):
        self.weight.unlink()
        with self.assertRaises(ToolError):
            self.run_service()
        self.assertEqual(self.loads, [])

    def test_cache_unique_outputs_inputs_unchanged_and_binary_encoding(self):
        original_hashes = [sha256(self.before), sha256(self.after)]
        first, second = self.run_service(), self.run_service()
        self.assertEqual(len(self.loads), 1)
        self.assertNotEqual(first.run_id, second.run_id)
        self.assertTrue(first.diagnostics['model_loaded_this_call'])
        self.assertFalse(second.diagnostics['model_loaded_this_call'])
        self.assertEqual(first.diagnostics['changed_pixels'], 20)
        for result in (first, second):
            for artifact in result.artifacts:
                self.assertTrue(Path(artifact['path']).is_file())
            with Image.open(result.artifacts[0]['path']) as image:
                self.assertEqual(image.mode, 'L')
                self.assertEqual(set(np.asarray(image).flatten()), {0, 1})
        self.assertEqual(original_hashes, [sha256(self.before), sha256(self.after)])

    def test_backend_invalid_label_becomes_tool_error(self):
        class BadBackend(FakeBackend):
            def detect(self, before, after):
                return np.full((256, 256), 255, dtype=np.uint8)
        self.service.backend_factory = BadBackend
        with self.assertRaises(ToolError):
            self.run_service()
        self.assertFalse((self.root / 'out').exists())


if __name__ == '__main__':
    unittest.main()
