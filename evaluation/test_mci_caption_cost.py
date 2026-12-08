"""CPU fixtures for caption-call semantics and extra timing summaries."""
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

from .mci_caption_cost import caption_from_sequence, generate_caption, main, timing_summary
from .core import ROOT


class MCICaptionCostTests(unittest.TestCase):
    def test_original_token_filter_key_order_and_trailing_space(self):
        vocab = {'<START>': 0, '<END>': 1, '<NULL>': 2, 'a': 3, 'building': 4}
        sequence = [0, 3, 4, 2, 1]
        expected = ''
        for index in [i for i in sequence if i not in {vocab['<START>'], vocab['<END>'], vocab['<NULL>']}]:
            expected += list(vocab.keys())[index] + ' '
        self.assertEqual(caption_from_sequence(sequence, vocab), expected)
        self.assertEqual(expected, 'a building ')
        self.assertEqual(caption_from_sequence([0, 1, 2], vocab), '')

    def test_original_forward_order_greedy_k1_and_no_grad(self):
        calls = []
        a, b = torch.ones(1), torch.ones(1) * 2
        feat_a, feat_b = object(), object()
        cap_a, cap_b = object(), object()
        def encoder(x, y):
            self.assertTrue(torch.equal(x, a))
            self.assertTrue(torch.equal(y, b))
            calls.append('encoder')
            return feat_a, feat_b
        def trans(x, y):
            self.assertIs(x, feat_a)
            self.assertIs(y, feat_b)
            calls.append('encoder_trans_complete')
            return cap_a, cap_b, object()
        def sample(x, y, k):
            self.assertIs(x, cap_a)
            self.assertIs(y, cap_b)
            self.assertEqual(k, 1)
            self.assertFalse(torch.is_grad_enabled())
            calls.append('sample')
            return [0, 3, 1]
        detector = types.SimpleNamespace(device='cpu',
            word_vocab={'<START>': 0, '<END>': 1, '<NULL>': 2, 'unchanged': 3},
            model=types.SimpleNamespace(encoder=encoder, encoder_trans=trans,
                                       decoder=types.SimpleNamespace(sample=sample)))
        with patch('evaluation.mci_caption_cost.preprocess_image', side_effect=[a, b]) as preprocess:
            self.assertEqual(generate_caption(detector, 'A.png', 'B.png'), 'unchanged ')
            self.assertEqual([call.args[0] for call in preprocess.call_args_list], ['A.png', 'B.png'])
        self.assertEqual(calls, ['encoder', 'encoder_trans_complete', 'sample'])

    def test_summary_uses_all_sixty_without_filtering(self):
        values = np.arange(60, dtype=np.float64) / 1000
        values[-1] = 9  # Keep an extreme observed elapsed value.
        result = timing_summary(values)
        self.assertEqual(result['mean_ms'], float((values * 1000).mean()))
        self.assertEqual(result['max_ms'], 9000)
        for invalid in (values[:-1], np.full(60, -1.), np.full(60, float('nan'))):
            with self.assertRaises(ValueError):
                timing_summary(invalid)

    def test_appendix_refuses_overwrite_or_incomplete_detection_audit(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'evaluation') as directory:
            base = Path(directory)
            with self.assertRaisesRegex(ValueError, 'Complete the serial'):
                main(['--base', str(base)])
            (base / 'mci_caption_cost.json').write_text('{}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Never overwrite'):
                main(['--base', str(base)])


if __name__ == '__main__':
    unittest.main()
