"""Web quick-screen evidence only. No image warp or independent alignment claim."""
from PIL import Image, ImageFilter, ImageStat


def informative(path):
    with Image.open(path) as image:
        return max(ImageStat.Stat(image.convert("RGB")).stddev) >= 2.0


def compare_native_layout(pair):
    """Compare co-located structures at the original grid, without fitting shifts."""
    import numpy as np

    def blocks(path):
        with Image.open(path) as image:
            gray = image.convert("L")
            if gray.size != (256, 256):
                raise ValueError("requires_rgb256_target")
            # Suppress fine noise and broad illumination gradients.
            band = np.asarray(gray.filter(ImageFilter.GaussianBlur(2)), dtype=float)
            band -= np.asarray(gray.filter(ImageFilter.GaussianBlur(12)), dtype=float)
        tiles = band.reshape(4, 64, 4, 64).transpose(0, 2, 1, 3).reshape(16, -1)
        return tiles - tiles.mean(axis=1, keepdims=True)

    first, second = blocks(pair.before.path), blocks(pair.after.path)
    scale = np.sqrt((first ** 2).mean(axis=1) * (second ** 2).mean(axis=1))
    valid = (first.std(axis=1) >= 2) & (second.std(axis=1) >= 2)
    corr = np.divide((first * second).mean(axis=1), scale, out=np.zeros(16), where=valid)
    rows, cols = np.where((corr >= 0.40).reshape(4, 4))
    quadrants = set(zip(rows // 2, cols // 2))
    # Two separated matches suffice for a preview, never for strict geometry.
    passed = len(quadrants) >= 2
    return dict(method="native_layout_v3", correlations=corr.tolist(),
                informative_blocks=int(valid.sum()), matched_blocks=len(rows), passed=passed)
