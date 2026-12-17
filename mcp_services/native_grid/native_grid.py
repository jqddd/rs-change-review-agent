"""Resolve ordered RGB inputs against an administrator-pinned native-product index."""
import hashlib
import io
import json
import sqlite3
from pathlib import Path

import numpy as np

ANCHOR = 12
STRIDE = 64
SIZE = 256


def pixels_sha256(rgb):
    return hashlib.sha256(rgb.tobytes(order="C")).hexdigest()


def read_rgb(payload):
    """Read the original uint8 RGB storage order. Never resize, orient, or color-convert."""
    try:
        from PIL import Image
    except ImportError:
        Image = None
    if Image is not None and (payload.startswith(b"\x89PNG") or payload.startswith(b"\xff\xd8")):
        with Image.open(io.BytesIO(payload)) as image:
            if (image.mode != "RGB" or "transparency" in image.info
                    or any("nodata" in k.lower().replace("_", "") for k in image.info)
                    or (image.format == "PNG" and payload[24:26] != bytes([8, 2]))):
                raise ValueError("Expected fully valid uint8 RGB")
            return np.array(image)
    try:
        from rasterio.io import MemoryFile
    except ImportError as exc:
        raise ValueError("This image encoding needs the rasterio reader") from exc
    with MemoryFile(payload) as memory, memory.open() as image:
        if (image.count != 3 or image.dtypes != ("uint8",) * 3
                or tuple(c.name for c in image.colorinterp) != ("red", "green", "blue")
                or not image.read_masks().all() or "scene_c_nodata_mask" in image.tags()
                or image.tags().get("transparency") is not None):
            raise ValueError("Expected fully valid uint8 RGB")
        return image.read().transpose(1, 2, 0)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def embedded_extent_agrees(payload, verified):
    """A georeferenced TIFF can assert an AOI independently from its RGB samples."""
    if not payload.startswith((b"II", b"MM")):
        return True
    from rasterio.io import MemoryFile
    with MemoryFile(payload) as memory, memory.open() as dataset:
        if dataset.gcps[0] or dataset.rpcs is not None:
            return False
        if dataset.crs is None and dataset.transform.is_identity:
            return True
        bounds = verified["window_projected_bounds"]
        if not bounds or dataset.crs is None or dataset.crs.to_epsg() != verified["source"]["crs_epsg"]:
            return False
        # Check the affine itself, including the signs of both axes and any rotation.
        expected = ((bounds["maxx"]-bounds["minx"])/SIZE, 0, bounds["minx"], 0,
                    (bounds["miny"]-bounds["maxy"])/SIZE, bounds["maxy"])
        return np.allclose(tuple(dataset.transform)[:6], expected, rtol=0, atol=1e-6)


class NativeGridIndex:
    def __init__(self, index_path, trusted_sha256, *, parent_cache=None):
        path = Path(index_path).resolve(strict=True)
        if not trusted_sha256 or file_sha(path) != trusted_sha256:
            raise ValueError("Native grid index differs from the deployment's trusted SHA-256")
        self.root = Path(parent_cache or path.parent).resolve(strict=True)
        self.sha = trusted_sha256
        self.db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
        self.db.row_factory = sqlite3.Row
        if self.db.execute("PRAGMA user_version").fetchone()[0] != 1:
            self.db.close()
            raise ValueError("Unsupported native product index")

    def close(self):
        self.db.close()

    def _locations(self, rgb, role):
        # One 64x64 search enumerates all possible residues of an arbitrary crop's
        # origin on the stored lattice. Entire-window equality is checked separately.
        hashes = {}
        starts = range(0, SIZE-STRIDE-ANCHOR+1, STRIDE)
        ox, oy = max(((x,y) for y in starts for x in starts),
                     key=lambda p: rgb[p[1]:p[1]+STRIDE, p[0]:p[0]+STRIDE]
                     .astype(np.float32).var(axis=(0,1)).sum())
        for y in range(oy, oy+STRIDE):
            for x in range(ox, ox+STRIDE):
                tile = rgb[y:y+ANCHOR, x:x+ANCHOR]
                if np.ptp(tile) >= 3:
                    hashes.setdefault(pixels_sha256(tile), []).append((x, y))
        if not hashes:
            return None
        keys = list(hashes)
        candidates = set()
        for pos in range(0, len(keys), 256):
            batch = keys[pos:pos+256]
            params = ",".join("?" for _ in batch)
            sql = f"SELECT digest,scene,x,y FROM anchors WHERE role=? AND digest IN ({params}) LIMIT 2049"
            hits = self.db.execute(sql, [role, *batch]).fetchall()
            if len(hits) > 2048:
                return None
            for digest, scene, sx, sy in hits:
                for x, y in hashes[digest]:
                    if sx >= x and sy >= y:
                        candidates.add((scene, sx-x, sy-y))
                        if len(candidates) > 512:
                            return None
        return candidates

    def _source(self, scene, x, y, a, b):
        record = self.db.execute("SELECT * FROM scenes WHERE id=?", (scene,)).fetchone()
        if not record or x < 0 or y < 0 or x+SIZE > record["width"] or y+SIZE > record["height"]:
            return None
        parents = {}
        for role, child in (("before", a), ("after", b)):
            member_path = record[role+"_path"].replace(chr(92), "/")
            p = (self.root / member_path).resolve(strict=True)
            if not p.is_relative_to(self.root):
                raise ValueError("Parent path escapes the release cache")
            data = p.read_bytes()
            if hashlib.sha256(data).hexdigest() != record[role+"_sha"]:
                raise ValueError("Parent asset differs from the verified release member")
            parent = read_rgb(data)
            if not np.array_equal(parent[y:y+SIZE, x:x+SIZE], child):
                return None
            parents[role] = str(p)
        source = json.loads(record["source"])
        window_bounds = None
        if source.get("projected_bounds"):
            bounds = source["projected_bounds"]
            dx = (bounds["maxx"] - bounds["minx"]) / record["width"]
            dy = (bounds["maxy"] - bounds["miny"]) / record["height"]
            window_bounds = dict(minx=bounds["minx"]+x*dx, maxx=bounds["minx"]+(x+SIZE)*dx,
                                 maxy=bounds["maxy"]-y*dy, miny=bounds["maxy"]-(y+SIZE)*dy)
        return dict(source=source, native_product=json.loads(record["product"]),
                    parents=parents, parent_sha256={k:record[k+"_sha"] for k in parents},
                    parent_shape=[record["height"], record["width"]],
                    window_projected_bounds=window_bounds,
                    window=[x, y, x+SIZE, y+SIZE])

    def lookup(self, before, after, expected=None):
        """Only expected dictionary fields supplied by a trusted AOI/order may constrain a match."""
        evidence = dict(index_sha256=self.sha)
        try:
            payloads = [Path(p).read_bytes() for p in (before,after)]
            a,b = map(read_rgb,payloads)
            if a.shape != (SIZE,SIZE,3) or b.shape != a.shape:
                return dict(evidence, status="not_found", reason="outside_supported_tile_shape")
            da,db = pixels_sha256(a),pixels_sha256(b)
            evidence["pixel_sha256"] = dict(before=da,after=db)
            if da == db:
                return dict(evidence, status="conflict", reason="indistinguishable_temporal_roles")
            exact = self.db.execute("SELECT scene,x,y FROM tiles WHERE before=? AND after=?", (da,db)).fetchall()
            left,right = self._locations(a,0),self._locations(b,1)
            if left is None or right is None:
                return dict(evidence,status="not_found",reason="ambiguous_repeated_source_content")
            candidates = left & right
            if {tuple(v) for v in exact} - candidates:
                return dict(evidence,status="not_found",reason="insufficient_distinctive_source_anchors")
            one_known = bool(left or right)
            if not candidates and not one_known:
                swapped = self.db.execute("SELECT 1 FROM tiles WHERE before=? OR after=? LIMIT 1",(db,da)).fetchone()
                one_known = bool(swapped)
            supported = []
            for scene,x,y in candidates:
                verified = self._source(scene,x,y,a,b)
                if verified:
                    supported.append(verified)
            if not supported:
                return dict(evidence,status="conflict" if (one_known or candidates) else "not_found",
                            reason="ordered_pair_or_window_not_reproduced" if (one_known or candidates)
                            else "no_registered_source")
            if len(supported)!=1:
                return dict(evidence,status="conflict",reason="ambiguous_source_or_window")
            verf = supported[0]
            if not all(embedded_extent_agrees(payload,verf) for payload in payloads):
                return dict(evidence,status="conflict",reason="unverified_input_georeference")
            if expected is not None:
                if not isinstance(expected, dict) or not expected:
                    return dict(evidence,status="conflict",reason="invalid_expected_source")
                fields = {**{k:verf["source"][k] for k in ("dataset","revision","row")}, "window":verf["window"]}
                if any(k not in fields or v!=fields[k] for k,v in expected.items()):
                    return dict(evidence,status="conflict",reason="different_from_requested_source_or_aoi")
            return dict(evidence,**verf,status="verified",basis="ordered_native_product_window",
                        certifies_pixel_alignment=False)
        except (OSError,ValueError,sqlite3.Error) as exc:
            return dict(evidence,status="conflict",reason="source_or_input_integrity_failure",detail=str(exc))
