"""Frozen RGB pair descriptors from the project's verified SAM ViT-B encoder."""
from pathlib import Path
import time

import numpy as np
from PIL import Image


class SAMPairEncoder:
    """Use SAM's image resize/normalization, then pool its spatial feature grid."""

    def __init__(self, device):
        from algorithms.anychange.backend import AnyChangeBackend, checkpoint_profile

        started = time.perf_counter()
        self.backend = AnyChangeBackend(checkpoint_profile(), device)
        self.load_seconds = time.perf_counter() - started

    def describe(self, before: Path, after: Path):
        import torch
        from torchange.models.segment_any_change.segment_anything.utils.transforms import ResizeLongestSide

        sam = self.backend.model.sam
        resize = ResizeLongestSide(sam.image_encoder.img_size)
        vectors = []
        with torch.inference_mode():
            for path in (before, after):
                with Image.open(path) as image:
                    if image.mode != "RGB" or image.size != (256, 256):
                        raise ValueError("SAM domain descriptor expects RGB256")
                    data = resize.apply_image(np.asarray(image))
                tensor = torch.as_tensor(data, device=self.backend.device).permute(2, 0, 1)
                feature = sam.image_encoder(sam.preprocess(tensor.float())[None])
                pooled = feature.mean(dim=(-2, -1))[0]
                if not pooled.isfinite().all() or pooled.norm() <= 0:
                    raise ValueError("SAM encoder produced an invalid descriptor")
                vectors.append(torch.nn.functional.normalize(pooled, dim=0))
            pair = torch.cat(((vectors[0] + vectors[1]) / 2, (vectors[0] - vectors[1]).abs()))
        return torch.nn.functional.normalize(pair, dim=0).cpu().numpy()
