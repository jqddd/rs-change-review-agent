"""Pair, tile and restore RGB imagery on the T1 grid (non-overlapping windows)."""
import argparse
from contextlib import ExitStack, contextmanager
import json
from uuid import uuid4
if __package__:
    from .handoff import write_tile, verify_tile, windows
else:
    from handoff import write_tile, verify_tile, windows
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window


def metadata(ds):
    return dict(width=ds.width, height=ds.height, bands=ds.count, dtype=list(ds.dtypes),
                nodata=[str(v) if v is not None else None for v in ds.nodatavals],
                crs=ds.crs.to_wkt() if ds.crs else None, transform=list(ds.transform)[:6])


def inspect_pair(before, after):
    with rasterio.open(before) as a, rasterio.open(after) as b:
        return {"before": metadata(a), "after": metadata(b), "same_grid_metadata":
                (a.shape, a.crs, a.transform) == (b.shape, b.crs, b.transform)}


@contextmanager
def prepare_pair_grid(before, after, pixel_aligned=False):
    with ExitStack() as stack:
        a,b = [stack.enter_context(rasterio.open(p)) for p in (before, after)]
        for ds in (a,b):
            if ds.count != 3 or set(ds.dtypes) != {"uint8"}:
                raise ValueError("RGB backend requires three uint8 bands in R,G,B order")
        b_valid = None
        if bool(a.crs) != bool(b.crs):
            raise ValueError("Mixed georeferenced and pixel-only inputs")
        if not a.crs:
            if not pixel_aligned or a.shape != b.shape or a.transform != b.transform:
                raise ValueError("Pixel-only inputs require confirmed same grid and equal dimensions")
        elif (a.shape,a.crs,a.transform) != (b.shape,b.crs,b.transform):
            # Combine validity on the source grid before reprojection: a single
            # invalid required band must invalidate the whole RGB observation.
            folder = stack.enter_context(TemporaryDirectory())
            path = Path(folder)/"valid.tif"
            with rasterio.open(path,"w",driver="GTiff",width=b.width,height=b.height,
                               count=1,dtype="uint8",crs=b.crs,transform=b.transform,nodata=0) as dst:
                for _, window in b.block_windows(1):
                    dst.write(b.read_masks((1,2,3),window=window).all(axis=0).astype("uint8"),1,window=window)
            source = stack.enter_context(rasterio.open(path))
            b_valid = stack.enter_context(WarpedVRT(source,crs=a.crs,transform=a.transform,
                                         width=a.width,height=a.height,resampling=Resampling.nearest))
            b = stack.enter_context(WarpedVRT(b,crs=a.crs,transform=a.transform,
                                width=a.width,height=a.height,add_alpha=True,
                                resampling=Resampling.nearest))
        yield a,b,b_valid


def tile_pair(before,after,out,size=256,pixel_aligned=False, *, valid_after=None):
    out=Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with ExitStack() as stack:
        a,b,b_valid = stack.enter_context(prepare_pair_grid(before,after,pixel_aligned))
        tmp = stack.enter_context(TemporaryDirectory(dir=out.parent))
        for source, explicit in ((before, None), (after, valid_after)):
            if Path(source).suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                continue
            with Image.open(source) as image:
                image.load()
                declared = image.info.get("NoData_mask")
                incomplete = image.info.get("fully_valid") == "false"
            if (incomplete or declared) and explicit is None:
                raise ValueError("Pair includes an image with invalid coverage; supply its registered validity mask")
            if declared and Path(declared).resolve() != Path(explicit).resolve():
                raise ValueError("Provided validity mask differs from the aligned PNG declaration")
        coverage = None
        if valid_after is not None:
            coverage = stack.enter_context(rasterio.open(valid_after))
            if (coverage.count != 1 or coverage.dtypes != ("uint8",)
                    or (coverage.shape, coverage.crs, coverage.transform) != (a.shape, a.crs, a.transform)
                    or isinstance(b, WarpedVRT)):
                raise ValueError("Explicit T2 validity requires a single uint8 band on the matched input grid")
        stage=Path(tmp)/"tiles"
        stage.mkdir()
        tiles=list(windows(a.width,a.height,size))
        batch=uuid4().hex
        total=0
        for t in tiles:
            w,h=t["w"],t["h"]
            window=Window(t["x"],t["y"],w,h)
            valid=np.ones((h,w),dtype=bool)
            for ds in (a,b):
                valid &= ds.read_masks((1,2,3),window=window).all(axis=0)
                if isinstance(ds,WarpedVRT):
                    valid &= ds.read(4,window=window)>0
            if b_valid is not None:
                valid &= b_valid.read(1,window=window)>0
            if coverage is not None:
                explicit_valid = coverage.read(1,window=window)
                if not np.isin(explicit_valid,(0,1)).all():
                    raise ValueError("Explicit validity must contain only 0 and 1")
                valid &= explicit_valid == 1
            fully_valid = (w, h) == (size, size) and bool(valid.all())
            for key,ds in (("A",a),("B",b)):
                buf=np.zeros((size,size,3),dtype="uint8")
                buf[:h,:w]=ds.read((1,2,3),window=window).transpose(1,2,0)
                write_tile(stage/f"{t['id']}_{key}.png",buf,batch,t["id"],key, fully_valid=fully_valid)
            buf=np.zeros((size,size),dtype="uint8")
            buf[:h,:w]=valid
            write_tile(stage/f"{t['id']}_valid.png",buf,batch,t["id"],"valid")
            t.update(valid_pixels=int(valid.sum()),padded=(w,h)!=(size,size))
            total+=int(valid.sum())
        if not total:
            raise ValueError("No shared valid pixels")
        manifest=dict(batch=batch,grid=metadata(a),size=size,tiles=tiles,valid_pixels=total,
                      sources=[str(Path(p).resolve()) for p in (before,after)])
        (stage/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
        stage.rename(out)
    return out/"manifest.json"


def restore_mask(manifest,predictions,out):
    """predictions is a sequence of (tile id, path) pairs. Binary labels only."""
    manifest=Path(manifest)
    m=json.loads(manifest.read_text(encoding="utf-8"))
    g,size=m["grid"],m["size"]
    tiles=list(windows(g["width"],g["height"],size))
    if tiles!=[{key:t[key] for key in ("id","x","y","w","h")} for t in m["tiles"]]:
        raise ValueError("Invalid window manifest")
    files=dict(predictions)
    if len(files)!=len(predictions) or set(files)!={t["id"] for t in tiles}:
        raise ValueError("Missing, extra or duplicate prediction id")
    out=Path(out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        path=Path(tmp)/"restored.tif"
        with rasterio.open(path,"w",driver="GTiff",count=1,dtype="uint8",nodata=255,
                           width=g["width"],height=g["height"],crs=g["crs"],
                           transform=Affine(*g["transform"])) as ds:
            for t in tiles:
                with Image.open(files[t["id"]]) as im, Image.open(manifest.parent/f"{t['id']}_valid.png") as vm:
                    if any(i.mode!="L" or i.size!=(size,size) for i in (im,vm)):
                        raise ValueError("Expected tile-sized single-channel label and validity")
                    role=im.info.get("role")
                    if role not in ("prediction","skipped"):
                        raise ValueError("Expected a batch-bound prediction")
                    verify_tile(im,m["batch"],t["id"],role)
                    verify_tile(vm,m["batch"],t["id"],"valid")
                    if role=="skipped":
                        if not (np.asarray(im)==255).all():
                            raise ValueError("Skipped prediction must be NoData")
                        ds.write(np.full((t["h"],t["w"]),255,dtype="uint8"),1,
                                 window=Window(t["x"],t["y"],t["w"],t["h"]))
                        continue
                    label=np.asarray(im)[:t["h"],:t["w"]]
                    valid=np.asarray(vm)[:t["h"],:t["w"]]
                    if not np.isin(valid,[0,1]).all() or not np.isin(label[valid==1],[0,1]).all():
                        raise ValueError("Invalid binary encoding")
                    ds.write(np.where(valid,label,255).astype("uint8"),1,
                             window=Window(t["x"],t["y"],t["w"],t["h"]))
        path.rename(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    for name in ("inspect","tile"):
        cmd=sub.add_parser(name)
        cmd.add_argument("before")
        cmd.add_argument("after")
        if name=="tile":
            cmd.add_argument("out")
            cmd.add_argument("--pixel-aligned",action="store_true")
            cmd.add_argument("--size",type=int,default=256)
    cmd=sub.add_parser("restore")
    cmd.add_argument("manifest",type=Path)
    cmd.add_argument("predictions",type=Path,help="Directory containing <tile id>.png files")
    cmd.add_argument("out")
    args=p.parse_args()
    if args.action=="inspect":
        print(json.dumps(inspect_pair(args.before,args.after),indent=2))
    elif args.action=="tile":
        print(tile_pair(args.before,args.after,args.out,args.size,args.pixel_aligned))
    else:
        restore_mask(args.manifest,[(p.stem,p) for p in args.predictions.glob("*.png")],args.out)
