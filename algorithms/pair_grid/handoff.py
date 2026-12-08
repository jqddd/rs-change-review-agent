"""Batch-bound PNG handoff for aligned TinyCD tiles."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, PngImagePlugin


def windows(width, height, size):
    if size <= 0:
        raise ValueError("Tile size must be positive")
    for y in range(0, height, size):
        for x in range(0, width, size):
            yield dict(id=f"y{y}_x{x}", x=x, y=y, w=min(size, width-x), h=min(size, height-y))


def write_tile(path, values, batch, tile_id, role, *, fully_valid=None):
    info = PngImagePlugin.PngInfo()
    for key, value in (("batch", batch), ("tile_id", tile_id), ("role", role)):
        info.add_text(key, value)
    if fully_valid is not None:
        info.add_text("fully_valid", str(fully_valid).lower())
    Image.fromarray(values).save(path, pnginfo=info)


def verify_tile(image, batch, tile_id, role):
    if (image.info.get("batch"), image.info.get("tile_id"), image.info.get("role")) != (batch,tile_id,role):
        raise ValueError(f"Batch, tile or role mismatch: {tile_id} ({role})")


def infer(manifest, out, detect):
    m=json.loads(manifest.read_text(encoding="utf-8"))
    if m["size"] != 256:
        raise ValueError("TinyCD requires tile size 256")
    grid = m["grid"]
    if min(grid["width"], grid["height"]) <= 0 or ((grid["width"]+255)//256)*((grid["height"]+255)//256) > 256:
        raise ValueError("Tile batch exceeds the 256-window handoff limit")
    expected = list(windows(grid["width"], grid["height"], m["size"]))
    if expected != [{key: tile[key] for key in ("id", "x", "y", "w", "h")} for tile in m["tiles"]]:
        raise ValueError("Invalid tile IDs, coordinate windows or order")
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    records=[]
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/"predictions"
        stage.mkdir()
        for t in m["tiles"]:
            key=t["id"]
            paths=[manifest.parent/f"{key}_{name}.png" for name in ("A","B","valid")]
            for path,role in zip(paths,("A","B","valid")):
                with Image.open(path) as im:
                    verify_tile(im,m["batch"],key,role)
                    if im.size!=(256,256) or im.mode!=("L" if role=="valid" else "RGB"):
                        raise ValueError("Unexpected tile format")
                    if role=="valid":
                        valid=np.asarray(im)
                        if not np.isin(valid,[0,1]).all() or valid.sum()!=t["valid_pixels"]:
                            raise ValueError("Invalid coverage")
            reason = "padding" if t["padded"] else "partial_validity" if not valid.all() else None
            if reason:
                pred=np.full((256,256),255,dtype="uint8")
            else:
                pred=np.asarray(detect(str(paths[0]),str(paths[1])))
                if pred.shape!=(256,256) or not np.isin(pred,[0,1]).all():
                    raise ValueError("Unexpected TinyCD output")
                pred=pred.astype("uint8")
            write_tile(stage/f"{key}.png",pred,m["batch"],key,"skipped" if reason else "prediction")
            records.append(dict(tile_id=key,status="skipped" if reason else "detected",reason=reason))
        (stage/"coverage.json").write_text(json.dumps(dict(batch=m["batch"],tiles=records),indent=2))
        stage.rename(out)


if __name__=="__main__":
    import sys
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest","out","tinycd_dir"):
        p.add_argument(arg,type=Path)
    args=p.parse_args()
    sys.path.insert(0,str(args.tinycd_dir.resolve()))
    from inference import TinyCD
    backend=TinyCD(args.tinycd_dir/"pretrained_models/levir_best.pth",device="cpu")
    infer(args.manifest,args.out,backend.detect)
