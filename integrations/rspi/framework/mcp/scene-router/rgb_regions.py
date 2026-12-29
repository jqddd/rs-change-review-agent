"""Count regions only on a verified, full-coverage native RGB result."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def count_regions(path, digest, valid, changed):
    from algorithms.change_statistics.spatial import locate

    if not path.is_absolute() or path.resolve(strict=True) != path or path.stat().st_size > 2_000_000:
        raise ValueError("Invalid delivery path")
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("Unverified mask")
    with Image.open(BytesIO(data)) as image:
        if (image.format != "PNG" or image.mode != "L" or image.size not in ((256, 256), (512, 512))
                or "transparency" in image.info):
            raise ValueError("Expected an opaque native label PNG")
        mask = np.asarray(image)
    if mask.size != valid or not np.isin(mask, [0, 1]).all() or np.count_nonzero(mask) != changed:
        raise ValueError("Mask disagrees with the verified counts")
    # Use the same eight-connected components and minimum area as spatial products.
    _, regions = locate(mask == 1)
    return len(regions)


if __name__ == "__main__":
    source, filename, expected, valid_pixels, candidate_pixels = sys.argv[1:]
    sys.path.insert(0, source)
    print(count_regions(Path(filename), expected, int(valid_pixels), int(candidate_pixels)))
