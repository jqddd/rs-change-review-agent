"""Strict TinyCD inference preserving the existing numerical implementation."""
from __future__ import annotations

from pathlib import Path
import sys


class BuildingDetector:
    def __init__(self, weight_path: Path, device: str = "auto", *,
                 training_dataset: str = "LEVIR-CD", checkpoint_name: str = "levir_best.pth", model_factory=None):
        import torch
        import os
        torch.set_num_threads(int(os.environ.get("RS_NUM_THREADS", "4")))
        root = Path(__file__).resolve().parents[2]
        algorithm_dir = root / "algorithms" / "tinycd"
        sys.path.insert(0, str(algorithm_dir))
        from inference import TinyCD

        selected = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.device = torch.device(selected)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable. Use RS_DEVICE=cpu or install the correct NVIDIA driver")
        if self.device.type == "cuda":
            self.device = torch.device("cuda:0")
        self.weight_path = Path(weight_path).resolve()
        self.training_dataset = training_dataset
        self.checkpoint_name = checkpoint_name
        self.model = (model_factory or TinyCD)(self.weight_path, str(self.device))

    def detect(self, image_before: Path, image_after: Path):
        from mcp_services.common import validate_image
        before = validate_image(str(image_before), "image_before")
        after = validate_image(str(image_after), "image_after")
        return self.model.detect(str(before), str(after))

    def stability_evidence(self, before, after):
        import numpy as np
        import torch

        with torch.inference_mode():
            a, b = (self.model._preprocess(str(path)).to(self.device) for path in (before, after))
            probability = self.model.model(a, b)[0, 0].cpu().numpy()
            flipped = self.model.model(a.flip([-1]), b.flip([-1])).flip([-1])[0, 0].cpu().numpy()
        for values in (probability, flipped):
            if values.shape != (256, 256) or not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
                raise ValueError("Expected TinyCD sigmoid output on the RGB256 pixel grid")
        return probability, flipped

    def provenance(self) -> dict:
        import torch
        import torchvision
        details = {"implementation": "algorithms/tinycd/inference.py", "torch": torch.__version__,
                "torchvision": torchvision.__version__, "cuda_runtime": torch.version.cuda,
                "preprocessing": "RGB 256x256; ToTensor; ImageNet mean/std; no resizing",
                "prediction": "sigmoid > 0.5", "training_dataset": self.training_dataset,
                "checkpoint": "official " + self.checkpoint_name, "pretrained_downloads": False}
        if hasattr(self.model, 'load_report'):
            details['implementation'] = 'algorithms/tinycd_whu/inference.py'
            details['load_report'] = self.model.load_report
        return details
