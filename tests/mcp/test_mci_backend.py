"""Road class mapping and device adaptation tests without loading large weights."""
from pathlib import Path
import sys
import types
import unittest

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mcp_services.mci_road.backend import add_pos_embedding, add_pos_embedding_cd, load_current_state, road_mask_from_logits


class MciBackendTests(unittest.TestCase):
    def test_road_projection_is_three_class_argmax_not_road_threshold(self):
        logits = torch.zeros((1, 3, 256, 256))
        logits[:, 1, 0, 0] = 2
        logits[:, 1, 0, 1] = 2
        logits[:, 2, 0, 1] = 3  # Road logit positive but building wins -> 0.
        mask = road_mask_from_logits(logits)
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(int(mask.sum()), 1)
        self.assertEqual(mask[0, 0], 1)
        self.assertEqual(mask[0, 1], 0)

    def test_nonfinite_logits_rejected(self):
        logits = torch.zeros((1, 3, 256, 256))
        logits[0, 0, 0, 0] = float('nan')
        with self.assertRaises(ValueError):
            road_mask_from_logits(logits)

    def test_all_current_tensors_required_even_when_allowing_extras(self):
        model = nn.Linear(2, 3)
        state = dict(model.state_dict())
        state['old_unused.weight'] = torch.ones(1)
        report = load_current_state(model, state, True)
        self.assertEqual(report['ignored_checkpoint_tensor_count'], 1)
        del state['bias']
        with self.assertRaises(ValueError):
            load_current_state(model, state, True)

    def test_cpu_position_indices_match_original_arithmetic(self):
        class Neck(nn.Module):
            def __init__(self):
                super().__init__()
                self.w_embedding = nn.Embedding(8, 2)
                self.h_embedding = nn.Embedding(8, 2)
                self.w_embedding_CD = nn.Embedding(8, 2)
                self.h_embedding_CD = nn.Embedding(8, 2)
        model = Neck()
        x = torch.randn(1, 4, 3, 5)
        for function, suffix in ((add_pos_embedding, ''), (add_pos_embedding_cd, '_CD')):
            h = getattr(model, 'w_embedding' + suffix)(torch.arange(3))
            w = getattr(model, 'h_embedding' + suffix)(torch.arange(5))
            expected = torch.cat([w.unsqueeze(0).repeat(3, 1, 1), h.unsqueeze(1).repeat(1, 5, 1)], -1)
            expected = x + expected.permute(2, 0, 1).unsqueeze(0)
            self.assertTrue(torch.equal(expected, function(model, x)))


if __name__ == '__main__':
    unittest.main()
