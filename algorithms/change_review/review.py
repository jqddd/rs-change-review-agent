"""Review aligned binary change masks. Each run writes new candidates only."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from PIL import Image
import rasterio
from rasterio.features import sieve
from scipy import ndimage
from scipy.special import entr
from skimage.measure import label, regionprops
from skimage.morphology import remove_small_objects


def read_mask(path, foreground, shape=None):
    if foreground not in (1, 255):
        raise ValueError("foreground must be 1 or 255")
    with Image.open(path) as img:
        values = np.asarray(img)
    if values.ndim != 2 or values.dtype != np.uint8 or not np.isin(values, [0, foreground]).all():
        raise ValueError(f"Expected an 8-bit binary label image encoded 0/{foreground}: {path}")
    if shape is not None and values.shape != shape:
        raise ValueError(f"Grid size mismatch: {path}")
    return values == foreground


def agreement(a, b, valid):
    a, b = a[valid], b[valid]
    tp = int((a & b).sum())
    fp, fn = int((a & ~b).sum()), int((~a & b).sum())
    union = tp + fp + fn
    return dict(intersection=tp, only_first=fp, only_second=fn,
                iou=tp/union if union else None,
                f1=2*tp/(union+tp) if union else None)


def propose(method, mask, valid, size, connectivity):
    fg = mask & valid
    order = 1 if connectivity == 4 else 2
    if method == "sieve":
        if size > mask.size:
            raise ValueError("Sieve size exceeds raster size")
        out = sieve(fg.astype("uint8"), size=size, mask=valid, connectivity=connectivity)
    elif method == "remove_specks":
        out = remove_small_objects(fg, min_size=size, connectivity=order)
    elif method == "fill_holes":
        # Invalid cells connect to the exterior and must never seed a filled hole.
        regions = label(~fg, connectivity=order)
        exterior = np.unique(np.concatenate((regions[0], regions[-1], regions[:, 0],
                                             regions[:, -1], regions[~valid], [0])))
        small = np.bincount(regions.ravel()) < size
        small[exterior] = False
        out = fg | small[regions]
    else:
        raise ValueError(f"Unknown method: {method}")
    return np.where(valid, out, mask).astype(bool)


def run(req, root, destination):
    raster_profile = None
    raster_grid = None
    coverages = {}

    def load(key, shape=None):
        nonlocal raster_profile, raster_grid
        item = req[key]
        path = root / item["path"]
        if path.suffix.lower() in {".tif", ".tiff"}:
            with rasterio.open(path) as src:
                if src.count != 1 or src.dtypes != ("uint8",) or src.width * src.height > 16_777_216:
                    raise ValueError("Expected a single uint8 raster up to 16 megapixels")
                grid = (src.shape, src.crs, src.transform)
                if key == "mask":
                    raster_grid, raster_profile = grid, src.profile
                elif raster_grid != grid:
                    raise ValueError("Raster inputs must share the prediction grid")
                values = src.read(1)
                valid_data = src.read_masks(1) != 0
            if not np.isin(values[valid_data], (0, item["foreground"])).all():
                raise ValueError("Unexpected labels on valid raster cells")
            coverages[key] = valid_data
            return (values == item["foreground"]) & valid_data
        if raster_grid is not None:
            raise ValueError("Auxiliary label or validity raster must have the same format and grid")
        return read_mask(path, item["foreground"], shape)

    mask = load("mask")
    if "valid" in req:
        valid = load("valid", mask.shape)
        if raster_grid is not None:
            valid &= coverages["mask"]
    elif raster_grid is not None:
        valid = coverages["mask"].copy()
    elif req.get("fully_valid") is True:
        valid = np.ones_like(mask)
    else:
        raise ValueError("Declare fully_valid or supply a valid mask")
    if not valid.any():
        raise ValueError("Empty valid coverage")
    size, conn = req.get("size", 16), req.get("connectivity", 8)
    if type(size) is not int or size < 1 or conn not in (4, 8):
        raise ValueError("Expected positive integer size and connectivity 4 or 8")
    methods = req.get("methods", [])
    if not isinstance(methods, list) or len(set(methods)) != len(methods):
        raise ValueError("Expected a list of distinct methods")
    truth = load("reference", mask.shape) if "reference" in req else None
    report = dict(request=req, valid_pixels=int(valid.sum()), size=size, connectivity=conn,
                  candidates={}, applied=False)
    if truth is not None:
        report["baseline_vs_reference"] = agreement(mask, truth, valid)
    destination.mkdir(parents=True, exist_ok=True)
    final = destination / uuid4().hex
    with TemporaryDirectory(dir=destination) as scratch:
        work = Path(scratch) / "result"
        work.mkdir()

        def save(name, array):
            if raster_profile is not None:
                name = Path(name).with_suffix(".tif").name
                with rasterio.open(work/name, "w", **dict(raster_profile, driver="GTiff", nodata=255)) as dst:
                    dst.write(np.where(valid, array, 255).astype(np.uint8), 1)
                return name
            Image.fromarray(array.astype("uint8")).save(work / name)
            return name

        fg = valid & mask
        props = regionprops(label(fg, connectivity=1 if conn == 4 else 2))
        evidence = {}
        if "peer" in req:
            peer = load("peer", mask.shape)
            if raster_grid is not None and not coverages["peer"][valid].all():
                raise ValueError("Peer must cover the selected valid cells")
            evidence["disagreement"] = valid & (mask != peer)
            report["peer_agreement"] = agreement(mask, peer, valid)
            report["disagreement_file"] = save("disagreement.png", evidence["disagreement"])
        if "probability" in req:
            p = np.load(root / req["probability"], allow_pickle=False)
            if p.shape != mask.shape or not np.issubdtype(p.dtype, np.floating):
                raise ValueError("Expected same-grid floating probability NPY")
            if not np.isfinite(p[valid]).all() or np.any((p[valid]<0) | (p[valid]>1)):
                raise ValueError("Probability outside [0,1] or nonfinite")
            p = np.where(valid, p, 0)
            entropy = (entr(p) + entr(1-p))/np.log(2)
            evidence["entropy_bits"] = entropy
            np.save(work / "entropy_bits.npy", np.where(valid, entropy, np.nan))
        report["regions"] = []
        for prop in props:
            yy, xx = prop.coords.T
            # Choose an interior point (centroids may fall outside nonconvex regions).
            depth = ndimage.distance_transform_edt(np.pad(prop.image, 1))[1:-1, 1:-1]
            dy, dx = np.unravel_index(depth.argmax(), depth.shape)
            y, x, bottom, right = prop.bbox
            region = dict(id=int(prop.label), area=int(prop.area), below_size=int(prop.area)<size,
                          bbox=[x,y,right,bottom], point_xy=[int(x+dx),int(y+dy)])
            for name, image in evidence.items():
                region["mean_"+name] = float(image[yy,xx].mean())
            if "peer" in req:
                roi = np.s_[max(y-4,0):bottom+4, max(x-4,0):right+4]
                region["peer_bbox_iou_pad4"] = agreement(mask[roi], peer[roi], valid[roi])["iou"]
            report["regions"].append(region)
        for method in methods:
            candidate = propose(method, mask, valid, size, conn)
            diff = candidate != mask
            record = dict(mask=save(method+".png", candidate), edits=int(diff.sum()),
                          added=int((diff & candidate).sum()), removed=int((diff & mask).sum()))
            if truth is not None:
                record["vs_reference"] = agreement(candidate, truth, valid)
                record["fixed"] = int((diff & (candidate == truth)).sum())
                record["harmed"] = int((diff & (candidate != truth)).sum())
                record["quality"] = ("regressed" if record["harmed"] > record["fixed"]
                                     else "improved" if record["fixed"] > record["harmed"] else "unchanged_error_count")
            else:
                record["quality"] = "unverified"
            report["candidates"][method] = record
        (work/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False),encoding="utf-8")
        work.rename(final)
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(run(json.loads(args.request.read_text(encoding="utf-8-sig")),args.request.resolve().parent,args.out))
