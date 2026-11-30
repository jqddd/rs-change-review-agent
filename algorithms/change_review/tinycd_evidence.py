"""Run in the existing TinyCD environment; export real pre-threshold probabilities."""
import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from registered_coverage import require_full_registration_coverage


def export(repo, before, after, out):
    for path in (before, after):
        with Image.open(path) as image:
            image.load()
            require_full_registration_coverage(path, image)
            if image.size != (256, 256) or image.mode != "RGB":
                raise ValueError("Expected aligned 256x256 RGB tiles")
    sys.path.insert(0, str(repo.resolve()))
    from inference import TinyCD

    backend = TinyCD(repo/"pretrained_models/levir_best.pth", device="cpu")
    a, b = [backend._preprocess(str(p)).to(backend.device) for p in (before, after)]
    with torch.inference_mode():
        prob = backend.model(a,b)[0,0].cpu().numpy()
        flipped = backend.model(a.flip([-1]), b.flip([-1])).flip([-1])[0,0].cpu().numpy()
    if not np.isfinite([prob, flipped]).all() or np.min([prob, flipped]) < 0 or np.max([prob, flipped]) > 1:
        raise ValueError("Expected sigmoid output in [0,1]")
    out.mkdir(parents=True, exist_ok=False)
    np.save(out/"probability.npy",prob)
    Image.fromarray((prob>0.5).astype("uint8")).save(out/"mask.png")
    Image.fromarray((flipped>0.5).astype("uint8")).save(out/"flipped_peer.png")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("repo","before","after","out"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    export(args.repo,args.before,args.after,args.out)
