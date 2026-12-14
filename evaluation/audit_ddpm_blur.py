"""Independently repeat the first three predeclared positive blur cases."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .core import ROOT, counts, metrics, read_json, write_json
from .worker import configure_torch


def main():
    from algorithms.ddpm_cd.inference import DDPMCD, PROFILE, fixed_noise
    torch = configure_torch()
    base = ROOT / "work/model-suitability-eval-20261122"
    manifest = read_json(base / "prepared/manifest.json")
    stress = read_json(base / "prepared/stress_manifest.json")
    infos = [item for item in stress["images"] if item["transform"] == "blur_1_5" and item["building_pixels"] > 0][:3]
    with np.load(base / "clean/ddpm_cd/predictions.npz", allow_pickle=False) as saved:
        names, clean_masks = saved["names"].tolist(), saved["masks"].copy()
    with np.load(base / "stress/ddpm_cd/predictions.npz", allow_pickle=False) as saved:
        stress_names, stress_masks = saved["names"].tolist(), saved["masks"].copy()
    detector = DDPMCD(device="cuda", seed=0)
    rows = []
    figure = Image.new("RGB", (6*256, 3*292+30), "white")
    draw = ImageDraw.Draw(figure)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 15)
    headers = ["A (unchanged)", "Original B", "Blurred B (radius1.5)", "Building GT", "Clean prediction", "Blur prediction"]
    for col, header in enumerate(headers):
        draw.text((col*256+5, 5), header, fill="black", font=font)
    max_diff = None
    for index, info in enumerate(infos):
        original_b = Path(manifest["data_root"]) / "test/B" / info["source_name"]
        clean = detector.detect(info["paths"]["A"], str(original_b)).astype(bool)
        blurred = detector.detect(info["paths"]["A"], info["paths"]["B"]).astype(bool)
        if not np.array_equal(clean, clean_masks[names.index(info["source_name"])]):
            raise ValueError("Repeated clean mask differs")
        if not np.array_equal(blurred, stress_masks[stress_names.index(info["name"])]):
            raise ValueError("Repeated blur mask differs")
        if index == 0:
            a, b = (detector._preprocess(Path(info["paths"][kind])).to(detector.device) for kind in ("A", "B"))
            with torch.inference_mode(), fixed_noise(0, detector.device):
                pruned = detector._predict_logits(a, b)
            with torch.inference_mode(), fixed_noise(0, detector.device):
                all_a, all_b = [], []
                for timestep in PROFILE["timesteps"]:
                    for image, collection in ((a, all_a), (b, all_b)):
                        encoder, decoder = detector.diffusion.feats(image, timestep)
                        collection.append(decoder)
                        del encoder, decoder
                full = detector.head(all_a, all_b)
            max_diff = float((full-pruned).abs().max().item())
            if max_diff != 0 or not np.array_equal(full.argmax(1)[0].cpu().numpy().astype(bool), blurred):
                raise ValueError("Full official features and pruned adapter disagree on blur case")
            del all_a, all_b, full, pruned, a, b
        with Image.open(info["paths"]["label"]) as image:
            truth = np.asarray(image)[:, :, 0] == 255
        rows.append(dict(name=info["source_name"], clean=metrics(counts(clean, truth)), blurred=metrics(counts(blurred, truth)),
                         clean_repeated_mask_equal=True, blur_repeated_mask_equal=True))
        y = 30+index*292
        for col, path in enumerate((info["paths"]["A"], original_b, info["paths"]["B"])):
            with Image.open(path) as image:
                if image.mode != "RGB" or image.size != (256, 256):
                    raise ValueError("Audit input format mismatch")
                figure.paste(image, (col*256, y))
        for col, mask in enumerate((truth, clean, blurred), 3):
            figure.paste(Image.fromarray(np.repeat((mask.astype(np.uint8)*255)[:, :, None], 3, axis=2)), (col*256, y))
        draw.text((5, y+260), info["source_name"] + " | first three predeclared building-positive cases", fill="black", font=font)
        print(rows[-1], flush=True)
    figure.save(base / "ddpm_blur_repeat_audit.png")
    write_json(base / "ddpm_blur_repeat_audit.json", dict(selection="first3 building-positive cases in predeclared blur subset, no outcome-based case selection",
               seed=0, repeated_cases=rows, full_decoder_feature_vs_pruned_logits_max_abs_diff=max_diff,
               conclusion="Clean and blur predictions independently reproduced. Full official decoder features match adapter logits exactly on first blur case. This supports a model/profile sensitivity finding under this fixed perturbation; not a universal statement about diffusion models."))


if __name__ == "__main__":
    main()
