"""T03 contract checks; no checkpoint download or full model initialization."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mcp_services.changeformer_dsifn.backend import binary_mask_from_logits, load_dsifn_state, preprocess


class DsifnTests(unittest.TestCase):
    def test_argmax_both_logits_not_positive_foreground_threshold(self):
        logits = torch.zeros(1, 2, 256, 256)
        logits[0, 1, 0, 0] = 1
        logits[0, 0, 0, 1] = 2
        logits[0, 1, 0, 1] = 1
        mask = binary_mask_from_logits(logits)
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(int(mask.sum()), 1)

    def test_nonfinite_or_wrong_grid_rejected(self):
        with self.assertRaises(ValueError):
            binary_mask_from_logits(torch.zeros(1, 2, 512, 512))
        with self.assertRaises(ValueError):
            binary_mask_from_logits(torch.full((1, 2, 256, 256), float('nan')))

    def test_checkpoint_cannot_silently_ignore_missing_tensors(self):
        model = torch.nn.Linear(2, 2)
        state = dict(model.state_dict())
        del state['bias']
        with self.assertRaises(ValueError):
            load_dsifn_state(model, {'model_G_state_dict': state})
        state['bias'] = torch.ones(3)
        with self.assertRaises(ValueError):
            load_dsifn_state(model, {'model_G_state_dict': state})

    def test_exact_preprocessing_and_reject_implicit_resizing(self):
        temp_root = ROOT / 'work/mcp-temp'
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as directory:
            path = Path(directory) / 'test.png'
            Image.new('RGB', (256, 256), (0, 255, 128)).save(path)
            tensor = preprocess(path)
            torch.testing.assert_close(tensor[0, :, 0, 0], torch.tensor([-1., 1., 128/255*2-1]))
            Image.new('RGB', (512, 512)).save(path)
            with self.assertRaises(ValueError):
                preprocess(path)
            Image.new('L', (256, 256)).save(path)
            with self.assertRaises(ValueError):
                preprocess(path)


if __name__ == '__main__':
    unittest.main()
