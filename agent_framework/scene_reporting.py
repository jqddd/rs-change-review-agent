"""Scene C review and statistics adapters for the existing scene_review service."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from agent_framework.scene_delivery import (prepare_building_statistics, read_bound_label_png,
                                            verify_building_statistics)
from agent_framework.scene_status import MaskScope


_QUESTIONS = {"building": ["pixels", "regions"]}
_REVIEW_MIN_PIXELS = 16


def _bound_pngs(mask, support, scope):
    if not isinstance(scope, MaskScope) or not all(
        isinstance(value, str) and value.strip()
        for value in (scope.request_id, scope.attempt_id, scope.input_grid_id, scope.mask_id, scope.valid_support_id)
    ):
        raise ValueError("Expected a bound request, attempt, input grid, mask and support")
    with Image.open(mask) as image:
        size = image.size
    values = read_bound_label_png(mask, scope.mask_id, size)
    coverage = read_bound_label_png(support, scope.valid_support_id, size)
    if (values > 1).any() or (coverage > 1).any():
        raise ValueError("Expected binary 0/1 mask and support PNGs")
    return values, coverage


def _review_regions(values, coverage):
    from scipy import ndimage
    from skimage.measure import label, regionprops

    regions = []
    for region in regionprops(label((values != 0) & (coverage != 0), connectivity=2)):
        top, left, bottom, right = region.bbox
        # Match the service's first deepest point, treating the box edges as background.
        depth = ndimage.distance_transform_edt(np.pad(region.image, 1))[1:-1, 1:-1]
        dy, dx = divmod(int(depth.argmax()), right - left)
        area = int(region.area)
        regions.append({"id": int(region.label), "area": area, "below_size": area < _REVIEW_MIN_PIXELS,
                        "bbox": [left, top, right, bottom], "point_xy": [left + dx, top + dy]})
    return regions


def _same_json(value, expected):
    return json.dumps(value, sort_keys=True) == json.dumps(expected, sort_keys=True)


def _check_work(work):
    if not work.is_dir() or any(work.iterdir()):
        raise ValueError("Expected an existing empty private work directory")


async def _invoke(invoke, tool, arguments, work):
    response = await invoke("scene_review", tool, arguments)
    with (work / "receipt.json").open("x", encoding="utf-8") as stream:
        json.dump({"service": "scene_review", "tool": tool, "arguments": arguments, "response": response},
                  stream, indent=2)
    return response


def _review_report(response, output_dir):
    if response.get("isError") is not False:
        raise ValueError("M6 tool call failed")
    result = response.get("structuredContent") or {}
    diagnostics = result.get("diagnostics") or {}
    if diagnostics.get("status", "ok") != "ok":
        raise ValueError("M6 business status did not succeed")
    artifacts = [artifact["path"] for artifact in result.get("artifacts", [])
                 if artifact.get("kind") == "mask_review_report"]
    if len(artifacts) != 1:
        raise ValueError("Expected one M6 review report")
    path = Path(artifacts[0]).resolve()
    if (not result.get("run_id") or path.parent.name != result["run_id"]
            or path.parent.parent != output_dir or path.name != "report.json"):
        raise ValueError("M6 report is outside the current run output directory")
    return diagnostics, json.loads(path.read_text(encoding="utf-8"))


async def review_mask(invoke, *, mask: Path, support: Path, scope: MaskScope, work: Path) -> dict:
    """Verify the review evidence and disclose small regions without changing the mask."""
    _check_work(work)
    _, coverage = _bound_pngs(mask, support, scope)
    valid_pixels = int(coverage.sum())
    if not valid_pixels:
        return {"accepted": False, "reason": "no_valid_pixels", "scope": scope}
    output_dir = work / "review"
    output_dir.mkdir()
    arguments = {"mask_path": str(mask), "valid_mask": str(support), "output_dir": str(output_dir)}
    response = await _invoke(invoke, "rs_review_change_mask", arguments, work)
    diagnostics, report = _review_report(response, output_dir)
    expected_request = {"mask": {"path": str(mask), "foreground": 1},
                        "valid": {"path": str(support), "foreground": 1},
                        "fully_valid": False, "methods": [], "size": _REVIEW_MIN_PIXELS, "connectivity": 8}
    regions = report.get("regions")
    if (not _same_json(report.get("request"), expected_request) or not isinstance(regions, list)
            or not _same_json(report.get("valid_pixels"), valid_pixels)
            or not _same_json(diagnostics.get("valid_pixels"), valid_pixels)
            or not _same_json(report.get("size"), _REVIEW_MIN_PIXELS)
            or not _same_json(report.get("connectivity"), 8)
            or report.get("applied") is not False or diagnostics.get("applied") is not False
            or report.get("candidates") != {} or diagnostics.get("candidates") != {}
            or not _same_json(diagnostics.get("region_count"), len(regions))):
        raise ValueError("M6 review does not match the bound mask, support or review mode")
    values, coverage = _bound_pngs(mask, support, scope)
    if not _same_json(regions, _review_regions(values, coverage)):
        raise ValueError("M6 region records differ from the bound mask and support")
    suspect = [region for region in regions if region["below_size"]]
    if not _same_json(diagnostics.get("suspect_regions"), suspect[:20]):
        raise ValueError("M6 summary differs from the persisted region review")
    return {"accepted": True, "reason": "small_regions_present" if suspect else None, "scope": scope,
            "small_region_count": len(suspect), "small_region_pixels": sum(region["area"] for region in suspect)}


async def measure_mask(invoke, *, mask: Path, support: Path, scope: MaskScope, work: Path,
                       questions: dict | None = None) -> dict:
    """Measure only the declared building pixels and regions in the bound support."""
    _check_work(work)
    if questions is not None and questions != _QUESTIONS:
        raise ValueError("M7 questions must request building pixels and regions")
    values, coverage = _bound_pngs(mask, support, scope)
    if not coverage.any():
        return {"scope": None, "reason": "no_valid_pixels", "changed_pixels": None, "valid_pixels": 0,
                "region_count": None, "report": None}
    prepared = prepare_building_statistics(
        work / "statistics_request.json", work / "statistics", mask=mask, mask_sha256=scope.mask_id,
        grid_size=values.shape[::-1], scheme="tinycd", valid_mask=support, valid_mask_sha256=scope.valid_support_id,
        scope=scope,
    )
    response = await _invoke(invoke, "rs_summarize_change_statistics", prepared.arguments, work)
    checked = verify_building_statistics(prepared, arguments=prepared.arguments, response=response)
    return {"scope": checked.scope, "changed_pixels": checked.changed_pixels, "valid_pixels": checked.valid_pixels,
            "region_count": checked.region_count, "report": checked.report}
