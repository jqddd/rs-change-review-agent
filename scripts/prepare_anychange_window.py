"""Extract one native, fully observed T18 window from co-gridded optical RGB GeoTIFFs."""

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import ColorInterp
from rasterio.warp import transform
from rasterio.windows import Window

SIZE = 256
RGB = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)


def local_file(value):
    path = Path(value).expanduser()
    if path.suffix.lower() not in {".tif", ".tiff"} or not path.is_file():
        raise argparse.ArgumentTypeError(f"Expected a local GeoTIFF: {path}")
    return path.resolve()


def grid(ds):
    if (ds.driver != "GTiff" or ds.crs is None or ds.transform.is_identity
            or not np.isfinite(tuple(ds.transform)).all() or ds.transform.determinant == 0):
        raise ValueError("A georeferenced GeoTIFF with an invertible transform is required")
    return ds.crs, ds.transform, ds.shape


def window_for(ds, args):
    if args.row_col is not None:
        row, col = args.row_col
    else:
        lon, lat = args.center_lonlat
        if not (-180 <= lon <= 180 and -90 <= lat <= 90):
            raise ValueError("Invalid WGS84 longitude or latitude")
        x, y = transform("EPSG:4326", ds.crs, [lon], [lat])
        i, j = ds.index(x[0], y[0])
        row, col = i - SIZE // 2, j - SIZE // 2
    if row < 0 or col < 0 or row + SIZE > ds.height or col + SIZE > ds.width:
        raise ValueError("The full 256x256 window must be inside both source images")
    return Window(col, row, SIZE, SIZE)


def check_date(ds, day):
    for key, value in ds.tags().items():
        if key.upper() in {"DATE_ACQUIRED", "ACQUISITION_DATE", "SENSING_TIME", "DATE_OBS"}:
            if value[:10] != day.isoformat():
                raise ValueError("Source acquisition date conflicts with --dates")


def read_rgb(ds, window, mask_path, day):
    check_date(ds, day)
    if ds.colorinterp not in (RGB, RGB + (ColorInterp.alpha,)) or set(ds.dtypes) != {"uint8"}:
        raise ValueError("Expected explicitly ordered uint8 RGB or RGBA optical bands")
    data = ds.read((1, 2, 3), window=window, masked=True)
    # The source visual products can contain all-zero fill even without NoData metadata.
    valid = ~np.ma.getmaskarray(data).any(axis=0) & (data.data != 0).any(axis=0)
    if ds.count == 4:
        valid &= ds.read(4, window=window) == 255
    if mask_path is not None:
        with rasterio.open(mask_path, driver="GTiff") as qa:
            check_date(qa, day)
            if grid(qa) != grid(ds) or qa.count != 1 or qa.dtypes != ("uint8",):
                raise ValueError("Each quality mask must be a co-gridded single-band uint8 GeoTIFF")
            mask = qa.read(1, window=window, masked=True)
            valid &= ~np.ma.getmaskarray(mask) & (mask.data == 1)
    if not valid.all():
        raise ValueError("Incomplete observation, non-valid QA or black fill. Choose a different window")
    return data.data, valid


def prepare(args):
    if args.dates[0] >= args.dates[1] or args.before.samefile(args.after):
        raise ValueError("Provide distinct source files in chronological order")
    with rasterio.open(args.before, driver="GTiff") as a, rasterio.open(args.after, driver="GTiff") as b:
        if grid(a) != grid(b):
            raise ValueError("Input grids differ. No registration or resampling is performed")
        window = window_for(a, args)
        masks = args.valid_masks or (None, None)
        images = [read_rgb(ds, window, mask, day) for ds, mask, day in zip((a, b), masks, args.dates)]
        profile = dict(driver="GTiff", crs=a.crs, transform=a.window_transform(window),
                       height=SIZE, width=SIZE, dtype="uint8", compress="deflate")
    args.output.mkdir(parents=True, exist_ok=False)
    for phase, day, (rgb, valid) in zip(("before", "after"), args.dates, images):
        with rasterio.open(args.output / f"{phase}.tif", "w", count=3, photometric="RGB", **profile) as dst:
            dst.write(rgb)
            dst.descriptions = ("R", "G", "B")
            dst.update_tags(DATE_ACQUIRED=day.isoformat())
        with rasterio.open(args.output / f"{phase}_valid.tif", "w", count=1, **profile) as dst:
            dst.write(valid.astype("uint8"), 1)
            dst.update_tags(DATE_ACQUIRED=day.isoformat())
    print(f"Prepared native T18 window (row={window.row_off}, col={window.col_off}) in {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=local_file, required=True)
    parser.add_argument("--after", type=local_file, required=True)
    parser.add_argument("--dates", nargs=2, type=date.fromisoformat, required=True, metavar=("BEFORE", "AFTER"))
    position = parser.add_mutually_exclusive_group(required=True)
    position.add_argument("--row-col", nargs=2, type=int, metavar=("ROW", "COL"), help="Zero-based top left")
    position.add_argument("--center-lonlat", nargs=2, type=float, metavar=("LON", "LAT"),
                          help="WGS84 point to place at zero-based pixel (128, 128)")
    quality = parser.add_mutually_exclusive_group(required=True)
    quality.add_argument("--valid-masks", nargs=2, type=local_file, metavar=("BEFORE_QA", "AFTER_QA"),
                         help="One aligned 0/1 validity raster per image")
    quality.add_argument("--confirm-fully-observed", action="store_true",
                         help="Use only with independent evidence of full coverage and no cloud in both windows")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    try:
        prepare(parser.parse_args())
    except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
