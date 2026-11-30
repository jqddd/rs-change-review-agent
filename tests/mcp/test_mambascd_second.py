"""Verify the portable scan against the official reference and SECOND IDs."""
import ast
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import numpy as np
from PIL import Image
import torch.nn.functional as F
from einops import rearrange, repeat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from algorithms.mambascd.portable_scan import selective_scan_torch
from mcp_services.mambascd_second.backend import SemanticChangeDetector, semantic_masks_from_logits


def official_reference():
    source = ROOT / 'algorithms/mambascd/reference/selective_scan_interface.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'selective_scan_ref')
    namespace = {'torch': torch, 'F': F, 'rearrange': rearrange, 'repeat': repeat}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['selective_scan_ref']


class PortableScanTests(unittest.TestCase):
    def compare(self, length, state_size=1, near_one=False, chunk_size=256):
        generator = torch.Generator().manual_seed(2411)
        batch, dim, groups = 2, 8, 4
        u = torch.randn(batch, dim, length, generator=generator) * .1
        delta = torch.randn(batch, dim, length, generator=generator) * .2
        a = -torch.rand(dim, state_size, generator=generator)
        if near_one:
            a *= .00001
        b = torch.randn(batch, groups, state_size, length, generator=generator) * .1
        c = torch.randn(batch, groups, state_size, length, generator=generator) * .1
        d = torch.randn(dim, generator=generator)
        bias = torch.randn(dim, generator=generator)
        expected = official_reference()(u, delta, a, b, c, d, delta_bias=bias, delta_softplus=True)
        actual = selective_scan_torch(u, delta, a, b, c, d, bias, True, chunk_size)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

    def test_grouped_short_non_power_of_two(self):
        self.compare(79, state_size=3, chunk_size=23)

    def test_long_near_one_decay_and_incomplete_chunk(self):
        self.compare(4099, near_one=True)

    def test_long_strong_decay_and_grouped_multistate(self):
        self.compare(1027, state_size=4)


class SemanticMappingTests(unittest.TestCase):
    def test_preprocessing_matches_official_float32_normalization_elementwise(self):
        reference_path = ROOT / 'algorithms/mambascd/reference/imutils.py'
        tree = ast.parse(reference_path.read_text(encoding='utf-8'))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'normalize_img')
        namespace = {'np': np}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(reference_path), 'exec'), namespace)
        values = np.random.default_rng(73).integers(0, 256, (512,512,3), dtype=np.uint8)
        expected = namespace['normalize_img'](values.astype(np.float32)).transpose(2,0,1)
        temp_root = ROOT / 'work/mcp-temp'
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as directory:
            path = Path(directory) / 'rgb.png'
            Image.fromarray(values).save(path)
            detector = SemanticChangeDetector.__new__(SemanticChangeDetector)
            detector.device = torch.device('cpu')
            actual = detector.preprocess(path).numpy()[0]
        self.assertTrue(np.array_equal(actual, expected))

    def test_wrong_task_checkpoint_rejected_before_network_import_or_loading(self):
        temp_root = ROOT / 'work/mcp-temp'
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as directory:
            weight = Path(directory) / 'wrong_task.pth'
            weight.write_bytes(b'not the published SECOND task checkpoint')
            with patch('mcp_services.mambascd_second.backend.import_network') as importer:
                with self.assertRaisesRegex(ValueError, 'SHA256'):
                    SemanticChangeDetector(weight, 'cpu')
                importer.assert_not_called()

    def test_seven_class_ids_are_not_shifted_and_changed_background_is_unassigned(self):
        cd = torch.zeros(1, 2, 512, 512)
        before = torch.zeros(1, 7, 512, 512)
        after = torch.zeros(1, 7, 512, 512)
        cd[0, 1, 2, 3] = 3
        before[0, 3, 2, 3] = 4  # Official tree=3, not 4.
        after[0, 5, 2, 3] = 4   # Official building=5, not 6.
        cd[0, 1, 3, 4] = 3     # Both heads still class0 -> unassigned.
        before[0, 6, 0, 0] = 4 # Outside change: zero it even if semantic is nonzero.
        output = semantic_masks_from_logits(cd, before, after)
        self.assertEqual(int(output['mask'].sum()), 2)
        self.assertEqual(output['semantic_before'][2, 3], 3)
        self.assertEqual(output['semantic_after'][2, 3], 5)
        self.assertEqual(output['semantic_before'][3, 4], 0)
        self.assertEqual(output['semantic_before'][0, 0], 0)

    def test_six_class_head_rejected(self):
        with self.assertRaises(ValueError):
            semantic_masks_from_logits(torch.zeros(1, 2, 512, 512),
                torch.zeros(1, 6, 512, 512), torch.zeros(1, 6, 512, 512))


if __name__ == '__main__':
    unittest.main()
