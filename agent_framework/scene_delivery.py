"""Prepare and verify Scene C M7 statistics on the selected pixel grid."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from agent_framework.scene_status import MaskScope


# These are encodings in the existing M7 service, independent of detector names.
_BUILDING_LABEL = {"tinycd": 1, "mci": 2}


@dataclass(frozen=True)
class StatisticsRequest:
    manifest: Path
    output_dir: Path
    mask: Path
    mask_sha256: str
    grid_size: tuple[int, int]
    scheme: str
    valid_mask: Path | None
    valid_mask_sha256: str | None
    scope: MaskScope | None
    tiff_transform: tuple[float, ...] | None
    tiff_crs: str | None

    @property
    def arguments(self):
        return {"analysis_manifest": str(self.manifest), "output_dir": str(self.output_dir)}

    @property
    def payload(self):
        source = {"scheme": self.scheme, "mask": str(self.mask)}
        if self.valid_mask is not None:
            source["valid_mask"] = str(self.valid_mask)
        elif self.tiff_transform is None:
            source["fully_valid"] = True
        return {
            "questions": {"building": ["pixels", "regions"]},
            "inputs": {"building": source},
        }


@dataclass(frozen=True)
class VerifiedStatistics:
    request: StatisticsRequest
    report: Path
    changed_pixels: int
    valid_pixels: int
    region_count: int

    @property
    def scope(self):
        return self.request.scope


def _verified_bytes(path, expected_sha256):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"Artifact hash mismatch: {path}")
    return data


def validate_label_image(image, size) -> None:
    """Check the stored pixel grid and encoding of an already opened label image."""
    error = "Expected opaque single-frame target-sized L PNG on the stored grid"
    if image.format != "PNG" or image.mode != "L" or image.size != size:
        raise ValueError(error)
    try:
        image.load()
        invalid = (getattr(image, "is_animated", False) or getattr(image, "n_frames", 1) != 1
                   or image.get_format_mimetype() == "image/apng" or "loop" in image.info
                   or "transparency" in image.info or image.getexif().get(274, 1) != 1)
    except (OSError, SyntaxError, TypeError) as exc:
        raise ValueError(error) from exc
    if invalid:
        raise ValueError(error)


def read_bound_label_png(path, expected_sha256, grid_size):
    """Read an opaque label raster from the bytes bound to the supplied digest."""
    data = _verified_bytes(path, expected_sha256)
    with Image.open(BytesIO(data)) as image:
        if path.suffix.lower() != ".png":
            raise ValueError(f"Expected an opaque, same-grid 8-bit label PNG: {path}")
        try:
            validate_label_image(image, grid_size)
        except ValueError as exc:
            raise ValueError(f"Expected an opaque, same-grid 8-bit label PNG: {path}") from exc
        return np.array(image)


def _read_restored_tiff(request):
    from itertools import chain

    from rasterio.io import MemoryFile
    from tifffile import PHOTOMETRIC, TiffFile

    if any(request.mask.with_name(request.mask.name + suffix).exists() for suffix in (".msk", ".aux.xml")):
        raise ValueError("Restored TIFF must store its validity metadata internally")
    data = _verified_bytes(request.mask, request.mask_sha256)
    with TiffFile(BytesIO(data)) as tiff:
        root_pages = iter(tiff.pages)
        image_page = next(root_pages, None)
        if image_page is None or image_page.is_mask:
            raise ValueError("Restored TIFF requires a primary label image")
        if (image_page.photometric != PHOTOMETRIC.MINISBLACK or image_page.samplesperpixel != 1
                or image_page.tags.get("ColorMap") is not None):
            raise ValueError("Restored TIFF requires an unindexed single-sample MINISBLACK label image")
        auxiliary = chain(root_pages, image_page.pages if image_page.subifds else ())
        mask_page = next(auxiliary, None)
        if mask_page is not None and (
            not mask_page.is_mask or mask_page.photometric != PHOTOMETRIC.MASK or mask_page.subifds
            or (mask_page.imagewidth, mask_page.imagelength) != (image_page.imagewidth, image_page.imagelength)
            or next(auxiliary, None) is not None
        ):
            raise ValueError("Restored TIFF must not contain independent image pages")
        for page in (image_page, mask_page):
            if page is not None:
                orientation = page.tags.get("Orientation")
                if orientation is not None and orientation.value != 1:
                    raise ValueError("Restored TIFF requires default orientation")
    with MemoryFile(data) as memory, memory.open() as image:
        crs = str(image.crs) if image.crs else None
        if (image.driver != "GTiff" or image.count != 1 or image.dtypes[0] != "uint8" or image.nodata != 255
                or (image.width, image.height) != request.grid_size
                or tuple(image.transform)[:6] != request.tiff_transform or crs != request.tiff_crs):
            raise ValueError("Restored TIFF disagrees with its bound uint8, nodata-255 grid")
        values = image.read(1)
        valid = image.read_masks(1) != 0
    if not np.array_equal(valid, values != 255):
        raise ValueError("Restored TIFF valid bits disagree with physical nodata pixels")
    return values, valid


def _measure(request):
    if request.tiff_transform is not None:
        values, valid = _read_restored_tiff(request)
    else:
        values = read_bound_label_png(request.mask, request.mask_sha256, request.grid_size)
        valid = np.ones(values.shape, dtype=bool)
        if request.valid_mask is not None:
            coverage = read_bound_label_png(request.valid_mask, request.valid_mask_sha256, request.grid_size)
            if not np.isin(coverage, (0, 1)).all():
                raise ValueError("Expected a 0/1 validity mask")
            valid = coverage == 1
    total = int(valid.sum())
    if total == 0:
        raise ValueError("No valid pixels")
    label = _BUILDING_LABEL[request.scheme]
    if (values[valid] > label).any():
        raise ValueError("Unknown label inside valid coverage")
    changed = valid & (values == label)
    count = int(changed.sum())
    return {"changed": count, "valid": total, "share": count / total}, changed


def prepare_building_statistics(manifest, output_dir, *, mask, mask_sha256, grid_size,
                                scheme, fully_valid=False, valid_mask=None, valid_mask_sha256=None,
                                scope: MaskScope | None = None, tiff_transform=None, tiff_crs=None):
    """Start an exclusive M7 run. Omit scope when replaying diagnostic artifacts."""
    is_tiff = Path(mask).suffix.lower() in {".tiff", ".tif"}
    if (type(fully_valid) is not bool or (valid_mask is None) != (valid_mask_sha256 is None)
            or sum((fully_valid, valid_mask is not None, is_tiff)) != 1):
        raise ValueError("Provide one explicit support source: fully_valid, a bound valid_mask or a restored TIFF")
    if is_tiff != (tiff_transform is not None) or (not is_tiff and tiff_crs is not None):
        raise ValueError("A restored TIFF requires the bound affine and CRS of the source grid")
    support_id = f"tiff-nodata:{mask_sha256}" if is_tiff else valid_mask_sha256 or "full"
    if scheme not in _BUILDING_LABEL:
        raise ValueError(f"Unsupported building label encoding: {scheme}")
    if len(grid_size) != 2 or any(type(size) is not int or size <= 0 for size in grid_size):
        raise ValueError("Expected a positive (width, height) grid size")
    if scope is not None and (
        scope.mask_id != mask_sha256 or scope.valid_support_id != support_id
    ):
        raise ValueError("M7 mask and support do not match the selected scope")
    request = StatisticsRequest(Path(manifest).resolve(), Path(output_dir).resolve(),
                                Path(mask).resolve(), mask_sha256, tuple(grid_size), scheme,
                                Path(valid_mask).resolve() if valid_mask is not None else None,
                                valid_mask_sha256, scope, tuple(tiff_transform) if is_tiff else None, tiff_crs)
    _measure(request)
    request.output_dir.mkdir()
    with request.manifest.open("x", encoding="utf-8") as stream:
        json.dump(request.payload, stream, indent=2)
        stream.write("\n")
    return request


def verify_building_statistics(request, *, arguments, response):
    """Verify the current call's raw MCP response in its exclusive run directory."""
    from algorithms.change_statistics.spatial import locate

    if (arguments != request.arguments
            or json.loads(request.manifest.read_text(encoding="utf-8")) != request.payload):
        raise ValueError("M7 invocation does not match the bound request")
    if response.get("isError") is not False:
        raise ValueError("M7 tool call failed")
    result = response.get("structuredContent") or {}
    summary = result.get("diagnostics", {}).get("building") or {}
    if summary.get("status") != "ok":
        raise ValueError("M7 building statistics did not succeed")
    reports = [artifact["path"] for artifact in result.get("artifacts", [])
               if artifact.get("kind") == "change_statistics"]
    if len(reports) != 1:
        raise ValueError("Expected one M7 statistics report")
    report = Path(reports[0]).resolve()
    run_id = result.get("run_id")
    if (not isinstance(run_id, str) or report.parent.name != run_id
            or report.parent.parent != request.output_dir or report.name != "statistics.json"):
        raise ValueError("M7 report is outside the current run output directory")

    pixels, changed = _measure(request)
    _, items = locate(changed)
    regions = {"count": len(items), "sizes": [item["area_pixels"] for item in items],
               "connectivity": 8, "min_pixels": 6, "items": items}
    building = json.loads(report.read_text(encoding="utf-8")).get("building") or {}
    expected = {"status": "ok", "scheme": request.scheme, "pixels": pixels}
    for row in (summary, building):
        if (not isinstance(row.get("mask"), str) or Path(row["mask"]).resolve() != request.mask
                or any(row.get(key) != value for key, value in expected.items())):
            raise ValueError("M7 statistics differ from the selected mask or valid coverage")
    if building.get("regions") != regions:
        raise ValueError("M7 regions differ from the selected mask or valid coverage")
    return VerifiedStatistics(request, report, pixels["changed"], pixels["valid"], len(items))
