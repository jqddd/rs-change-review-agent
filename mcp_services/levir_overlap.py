"""Fixed native-grid overlap window planning and mask composition for LEVIR."""
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path

import numpy as np

from mcp_services.native_grid.native_grid import read_rgb

TOOL = "schanger_levirplus_review_overlap"
CHECKPOINT = "5a8e7bfa3222354d12a55e1f205c86f2e4199384be7e7b91aefbc07ca8408530"
ROLES = ("before", "after")
SIZE = 256


def digest(data):
    return sha256(data).hexdigest()


def artifact(path):
    return dict(path=str(path), sha256=digest(path.read_bytes()))


def load_artifact(record):
    path = Path(record["path"])
    if not path.is_absolute():
        raise ValueError("Artifact path must be absolute")
    data = path.read_bytes()
    if digest(data) != record["sha256"]:
        raise ValueError("Artifact digest mismatch")
    return data


def mask(data, maximum=1):
    try:
        from PIL import Image
    except ImportError:
        from rasterio.io import MemoryFile
        with MemoryFile(data) as memory, memory.open() as image:
            if image.driver != "PNG" or image.count != 1 or not image.read_masks(1).all():
                raise ValueError("Invalid overlap PNG mask")
            values = image.read(1)
    else:
        with Image.open(BytesIO(data)) as image:
            if (image.format != "PNG" or image.mode != "L" or "transparency" in image.info
                    or any("nodata" in key.lower() for key in image.info)):
                raise ValueError("Invalid overlap PNG mask")
            values = np.array(image)
    if values.dtype != np.uint8 or values.shape != (SIZE, SIZE) or (values > maximum).any():
        raise ValueError("Invalid overlap grid mask")
    return values


def bound_parents(receipt, pair):
    if (receipt["status"], receipt["mode"], receipt["basis"], receipt["source"]["dataset"]) != (
        "verified", "native_product_reference_grid", "ordered_native_product_window", "levir_cd_plus"
    ):
        raise ValueError("Requires a verified LEVIR native-grid receipt")
    box = receipt["window"]
    x, y, right, bottom = box
    if any(type(v) is not int for v in box) or min(x, y) < 0 or (right-x, bottom-y) != (SIZE, SIZE):
        raise ValueError("Invalid native window")
    parents = {}
    for role in ROLES:
        bound = receipt["inputs"][role]
        if bound["path"] != pair[role]:
            raise ValueError("Receipt binds a different input")
        tile = read_rgb(load_artifact(bound))
        parent = read_rgb(load_artifact(dict(path=receipt["parents"][role], sha256=receipt["parent_sha256"][role])))
        if (tile.shape != (SIZE, SIZE, 3) or digest(tile.tobytes()) != receipt["pixel_sha256"][role]
                or list(parent.shape[:2]) != receipt["parent_shape"]
                or not np.array_equal(parent[y:bottom, x:right], tile)):
            raise ValueError("Parent window does not reproduce the ordered input pixels")
        parents[role] = parent
    return parents


def boxes(target, shape):
    x, y, _, _ = target
    height, width = shape
    shifted = [(y+dy, x+dx) for dy, dx in product((-128, 0, 128), repeat=2)
               if 0 <= y+dy <= height-SIZE and 0 <= x+dx <= width-SIZE]
    shifted.sort(key=lambda origin: (origin != (y, x), origin))
    return [[col, row, col+SIZE, row+SIZE] for row, col in shifted]


def crop(parent, box):
    left, top, right, bottom = box
    return parent[top:bottom, left:right]


def compose(target, window_boxes, predictions):
    x, y, _, _ = target
    yy, xx = np.indices((SIZE, SIZE))
    distances, projected = [], []
    for (left, top, _, _), prediction in zip(window_boxes, predictions, strict=True):
        u, v = xx+x-left, yy+y-top
        covered = (u >= 0) & (u < SIZE) & (v >= 0) & (v < SIZE)
        distances.append(np.where(covered, (u-127.5)**2+(v-127.5)**2, np.inf))
        projected.append(prediction[np.clip(v, 0, SIZE-1), np.clip(u, 0, SIZE-1)])
    if not np.isfinite(np.min(distances, axis=0)).all():
        raise ValueError("Overlap windows do not cover the target")
    owner = np.argmin(distances, axis=0).astype(np.uint8)
    return np.asarray(projected)[owner, yy, xx], owner


def save_image(path, values):
    from PIL import Image

    Image.fromarray(values).save(path)
    return artifact(path)


def run_overlap(pair, receipt, initial_mask, initial_sha256, output, predict):
    base = dict(path=initial_mask, sha256=initial_sha256)
    initial = mask(load_artifact(base))
    parents = bound_parents(receipt, pair)
    target = receipt["window"]
    window_boxes = boxes(target, receipt["parent_shape"])
    if len(window_boxes) < 2:
        return dict(status="not_applied", reason="no_additional_native_context")
    output.mkdir(parents=True)
    predictions, windows = [], []
    for i, box in enumerate(window_boxes):
        inputs = {}
        for role in ROLES:
            pixels = crop(parents[role], box)
            inputs[role] = dict(**save_image(output / f"window_{i}_{role}.png", pixels),
                                rgb_sha256=digest(pixels.tobytes()))
        path = output / f"window_{i}_mask.png"
        predict(inputs["before"]["path"], inputs["after"]["path"], path)
        prediction = artifact(path)
        values = mask(load_artifact(prediction))
        if i == 0 and not np.array_equal(values, initial):
            return dict(status="not_applied", reason="original_view_did_not_reproduce_m5")
        predictions.append(values)
        windows.append(dict(box=box, inputs=inputs, prediction=prediction))
    candidate, owner = compose(target, window_boxes, predictions)
    for i, window in enumerate(windows):
        window["selected_pixels"] = int((owner == i).sum())
    return dict(status="checked", checkpoint_sha256=CHECKPOINT, target=target, initial=base,
                windows=windows, candidate=save_image(output/"candidate.png", candidate),
                ownership=save_image(output/"ownership.png", owner))
