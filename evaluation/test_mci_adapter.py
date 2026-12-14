"""CPU-only semantic checks; no checkpoint construction or GPU measurement."""
import ast
from pathlib import Path
import tempfile
import types
import unittest

import cv2
import numpy as np
from PIL import Image
from imageio.v2 import imread
import torch
from torch import nn

from .mci_adapter import (ROOT, MEAN, STD, MCI, building_mask_from_logits,
                          load_current_state, preprocess_image)


class MCIAdapterTests(unittest.TestCase):
    def test_exact_original_preprocess(self):
        tree = ast.parse((ROOT / "Multi_change/predict.py").read_text(encoding="utf-8"))
        original_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Change_Perception")
        method = next(node for node in original_class.body if isinstance(node, ast.FunctionDef) and node.name == "preprocess")
        isolated = ast.Module(body=[method], type_ignores=[])
        namespace = dict(np=np, torch=torch, cv2=cv2, imread=imread)
        exec(compile(ast.fix_missing_locations(isolated), "original_preprocess", "exec"), namespace)
        rng = np.random.default_rng(29)
        with tempfile.TemporaryDirectory(dir=ROOT / "evaluation") as directory:
            a, b = Path(directory) / "a.png", Path(directory) / "b.png"
            Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)).save(a)
            Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)).save(b)
            expected = namespace["preprocess"](types.SimpleNamespace(mean=MEAN, std=STD), str(a), str(b))
            actual = (preprocess_image(a), preprocess_image(b))
            for original, adapted in zip(expected, actual):
                self.assertEqual(adapted.dtype, torch.float32)
                self.assertTrue(torch.equal(original, adapted))

    def test_three_class_argmax_then_building(self):
        logits = torch.zeros((1, 3, 256, 256), dtype=torch.float32)
        logits[:, 0] = 1
        logits[0, 1, 0, 0] = 5
        logits[0, 2, 0, 0] = 4  # Road wins; must stay negative.
        logits[0, 2, 0, 1] = 5
        logits[0, 0, 0, 2] = 5
        logits[0, 2, 0, 2] = 5  # Original numpy argmax tie -> background.
        mask = building_mask_from_logits(logits)
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(int(mask.sum()), 1)
        np.testing.assert_array_equal(mask[0, :3], [0, 1, 0])

    def test_logits_shape_and_finite_are_enforced(self):
        for logits in (torch.zeros((1, 2, 256, 256)), torch.zeros((1, 3, 128, 128)),
                       torch.zeros((1, 3, 256, 256), dtype=torch.int64)):
            with self.assertRaises(ValueError):
                building_mask_from_logits(logits)
        logits = torch.zeros((1, 3, 256, 256))
        logits[0, 0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            building_mask_from_logits(logits)

    def test_rejects_shape_and_mode_instead_of_resizing(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "evaluation") as directory:
            for name, array in (("gray.png", np.zeros((256, 256), np.uint8)),
                                ("small.png", np.zeros((128, 256, 3), np.uint8)),
                                ("alpha.png", np.zeros((256, 256, 4), np.uint8))):
                path = Path(directory) / name
                Image.fromarray(array).save(path)
                with self.subTest(name=name), self.assertRaises(ValueError):
                    preprocess_image(path)

    def test_state_extras_are_audited_and_current_tensors_strict(self):
        module = nn.Linear(2, 1)
        state = {"weight": torch.tensor([[2., 3.]]), "bias": torch.tensor([4.]),
                 "unused.old_weight": torch.ones(7)}
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            load_current_state(module, state)
        audit = load_current_state(module, state, allow_checkpoint_extras=True)
        self.assertTrue(torch.equal(module.weight, state["weight"]))
        self.assertEqual(audit["missing_keys"], [])
        self.assertEqual(audit["ignored_checkpoint_keys"], ["unused.old_weight"])
        self.assertEqual(audit["ignored_checkpoint_elements"], 7)
        with self.assertRaisesRegex(ValueError, "missing current"):
            load_current_state(module, {"weight": state["weight"]}, allow_checkpoint_extras=True)
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            load_current_state(module, dict(state, weight=torch.ones(2, 2)), allow_checkpoint_extras=True)

    def test_detect_disables_gradients_and_never_calls_caption_decoder(self):
        class Fixture(nn.Module):
            def forward(self, a, b):
                if torch.is_grad_enabled():
                    raise AssertionError("gradient tracking enabled")
                logits = torch.zeros((1, 3, 256, 256))
                logits[:, 2] = 1
                return logits
        detector = MCI.__new__(MCI)
        detector.device = torch.device("cpu")
        detector.model = Fixture().eval()
        with tempfile.TemporaryDirectory(dir=ROOT / "evaluation") as directory:
            path = Path(directory) / "rgb.png"
            Image.fromarray(np.zeros((256, 256, 3), np.uint8)).save(path)
            result = detector.detect(path, path)
            self.assertEqual(int(result.sum()), 256 * 256)


if __name__ == "__main__":
    unittest.main()
