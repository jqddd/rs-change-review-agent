"""Forest-specific protocol-independent checks; no large weights or GPU needed."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from algorithms.forest_change.inference import (
    MEAN, STD, ForestChangeDetector, binary_mask_from_logits, load_current_state,
    position_embedding, position_embedding_cd, preprocess_image,
)


class ForestChangeTests(unittest.TestCase):
    def test_unverified_checkpoint_rejected_before_pickle_loading(self):
        temp_root = ROOT / 'work/mcp-temp'
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as directory:
            path = Path(directory) / 'other_dataset.pth'
            path.write_bytes(b'not the official Forest-Change task checkpoint')
            with patch('torch.load') as loader:
                with self.assertRaises(ValueError):
                    ForestChangeDetector(path, 'cpu')
                loader.assert_not_called()

    def test_two_classes_only_not_levir_road_building(self):
        logits = torch.zeros((1, 2, 256, 256))
        logits[:, 1, 4:8, 6:10] = 1
        mask = binary_mask_from_logits(logits)
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(int(mask.sum()), 16)
        with self.assertRaises(ValueError):
            binary_mask_from_logits(torch.zeros((1, 3, 256, 256)))

    def test_nonfinite_and_integer_logits_rejected(self):
        logits = torch.zeros((1, 2, 256, 256))
        logits[0, 1, 1, 1] = float('inf')
        with self.assertRaises(ValueError):
            binary_mask_from_logits(logits)
        with self.assertRaises(ValueError):
            binary_mask_from_logits(torch.zeros((1, 2, 256, 256), dtype=torch.int64))

    def test_forest_normalization_and_no_resize(self):
        temp_root = ROOT / 'work/mcp-temp'
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as directory:
            path = Path(directory) / 'image.png'
            Image.new('RGB', (256, 256), (50, 100, 150)).save(path)
            tensor = preprocess_image(path)
            self.assertEqual(tuple(tensor.shape), (1, 3, 256, 256))
            expected = torch.tensor([(value - mean) / std for value, mean, std in zip((50, 100, 150), MEAN, STD)])
            torch.testing.assert_close(tensor[0, :, 0, 0], expected)
            Image.new('RGB', (480, 480)).save(path)
            with self.assertRaises(ValueError):
                preprocess_image(path)
            Image.new('L', (256, 256)).save(path)
            with self.assertRaises(ValueError):
                preprocess_image(path)

    def test_all_current_parameters_required(self):
        model = nn.Linear(2, 3)
        state = dict(model.state_dict())
        state['unused.weight'] = torch.ones(1)
        with self.assertRaises(ValueError):
            load_current_state(model, state)
        report = load_current_state(model, state, allow_extras=True)
        self.assertEqual(report['ignored_checkpoint_tensor_count'], 1)
        state['weight'] = torch.ones(3, 3)
        with self.assertRaises(ValueError):
            load_current_state(model, state, allow_extras=True)
        state = dict(model.state_dict())
        del state['bias']
        with self.assertRaises(ValueError):
            load_current_state(model, state, allow_extras=True)

    def test_positional_indices_follow_input_device(self):
        class Neck(nn.Module):
            def __init__(self):
                super().__init__()
                for key in ('h_embedding', 'w_embedding', 'h_embedding_CD', 'w_embedding_CD'):
                    setattr(self, key, nn.Embedding(8, 2))
        neck = Neck()
        x = torch.randn(2, 4, 3, 5)
        for func, suffix in ((position_embedding, ''), (position_embedding_cd, '_CD')):
            h = getattr(neck, 'w_embedding'+suffix)(torch.arange(3))
            w = getattr(neck, 'h_embedding'+suffix)(torch.arange(5))
            expected = torch.cat([w.unsqueeze(0).repeat(3, 1, 1), h.unsqueeze(1).repeat(1, 5, 1)], -1)
            expected = x + expected.permute(2, 0, 1).unsqueeze(0).repeat(2, 1, 1, 1)
            self.assertTrue(torch.equal(expected, func(neck, x)))


if __name__ == '__main__':
    unittest.main()
