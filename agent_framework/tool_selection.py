"""Registry-backed task and input prechecks, with scoped evaluation evidence."""
from datetime import date
from pathlib import Path

from agent_framework.domain_registry import ROOT, digest, load_registry, read_json

CONTRACTS = ROOT / "configs/registry/selection-contracts.json"


def field(document, dotted):
    value = document
    for key in dotted.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


ASSET_FIELDS = frozenset({"path", "policy_path", "policy_profile", "valid_mask", "series_path",
                          "probabilities", "image_path", "arrays_path"})


def referenced_files(value, parent):
    """Inspect file-valued contract fields, excluding descriptive source metadata."""
    if isinstance(value, list):
        return [path for item in value for path in referenced_files(item, parent)]
    if not isinstance(value, dict):
        return []
    paths = []
    for key, item in value.items():
        if key in {"source", "source_preparation", "identity"}:
            continue
        if key in ASSET_FIELDS and isinstance(item, str):
            paths.append(parent / item)
        elif isinstance(item, (dict, list)):
            paths.extend(referenced_files(item, parent))
    return paths


def raster_checks(manifest, contract, parent):
    """Read headers only. Models retain the complete radiometric and QA checks."""
    import rasterio

    errors, metadata, grids = [], {}, set()
    for key in contract.get("observation_paths", []):
        observation = manifest.get(key, {})
        if not isinstance(observation, dict):
            errors.append(f"{key} must be an observation object")
            continue
        bands = observation.get("bands")
        if isinstance(bands, list) and bands and isinstance(bands[0], dict):
            layers = bands
        elif observation.get("path"):
            default_bands = list(range(1, len(observation.get("band_order", [])) + 1)) or [observation.get("band", 1)]
            layers = [{"path": observation["path"], "band": index} for index in
                      (bands if isinstance(bands, list) else default_bands)]
        else:
            layers = [observation[name] for name in ("nir", "swir2") if name in observation]
        if contract.get("band_count") and len(layers) != contract["band_count"]:
            errors.append(f"{key}.bands requires {contract['band_count']} selected bands")
        if any(not isinstance(layer, dict) for layer in layers):
            errors.append(f"{key}.bands must contain valid band specifications")
            continue
        if contract.get("band_names") and [b.get("band_name") for b in layers] != contract["band_names"]:
            errors.append(f"{key}.bands must use the registered band names and order")
        for layer in layers:
            path = parent / layer.get("path", "")
            if not path.is_file():
                continue  # The file-presence check reports the actionable path.
            try:
                if path not in metadata:
                    with rasterio.open(path) as ds:
                        metadata[path] = {"size": [ds.width, ds.height], "bands": ds.count,
                                          "grid": (str(ds.crs), tuple(ds.transform), ds.width, ds.height)}
                header = metadata[path]
                index = layer.get("band")
                if type(index) is not int or not 1 <= index <= header["bands"]:
                    errors.append(f"{key}: invalid selected band index in {path.name}")
                if contract.get("size") and header["size"] != contract["size"]:
                    errors.append(f"{key}: native size must be {contract['size']}, found {header['size']}")
                grids.add(header["grid"])
            except rasterio.errors.RasterioError as exc:
                errors.append(f"{key}: cannot read raster header: {exc}")
    if len(grids) > 1:
        errors.append("Observation rasters must share the same grid")
    if manifest.get("task") == "multispectral_urban_change" and metadata:
        window = manifest.get("window", {})
        for header in metadata.values():
            for axis, dimension in (("col", 0), ("row", 1)):
                offset = window.get(f"{axis}_off")
                length = window.get("width" if axis == "col" else "height")
                if type(offset) is not int or type(length) is not int or offset < 0 or offset + length > header["size"][dimension]:
                    errors.append(f"window exceeds the source {axis} bounds")
    return errors


def manifest_checks(manifest, contract, manifest_path, operation):
    signature = contract.get("signature")
    if signature is None:
        return ["This tool requires direct RGB image paths"], [], []
    mismatches, missing = [], []
    for name, expected in signature.items():
        observed = field(manifest, name)
        if observed is None:
            missing.append(name)
        elif observed != expected:
            mismatches.append(f"{name} requires {expected!r}, found {observed!r}")
    if mismatches:
        return mismatches, missing, []
    for name in contract.get("required", []):
        value = field(manifest, name)
        if value is None or value == "" or value == [] or value == {}:
            missing.append(name)
    for name, expected in contract.get("equals", {}).items():
        value = field(manifest, name)
        if value is None:
            missing.append(name)
        elif type(value) is not type(expected) or value != expected:
            mismatches.append(f"{name} requires {expected!r}, found {value!r}")
    if operation == "point":
        for name in ("point.x", "point.y", "point.temporal", "point.coordinate_system"):
            if field(manifest, name) is None:
                missing.append(name)
        point = manifest.get("point")
        if not isinstance(point, dict):
            if point is not None:
                mismatches.append("point must be an object")
            point = {}
        if point and (point.get("temporal") not in {"before", "after"}
                      or point.get("coordinate_system") != "pixel_xy_zero_based"):
            mismatches.append("point requires before/after identity and pixel_xy_zero_based coordinates")
        for name in ("x", "y"):
            v = point.get(name)
            if v is not None and (type(v) not in (int, float) or not 0 <= v < 256):
                mismatches.append(f"point.{name} must be finite and in [0,256)")
    elif manifest.get("task") == "anychange_optical" and manifest.get("point") is not None:
        mismatches.append("A point prompt requires operation=point")
    dates = {}
    for name in contract.get("observation_paths", []):
        value = field(manifest, f"{name}.date")
        if value is not None:
            try:
                dates[name] = date.fromisoformat(value)
            except (ValueError, TypeError):
                mismatches.append(f"{name}.date requires an ISO date")
    if "before" in dates and "after" in dates and dates["before"] >= dates["after"]:
        mismatches.append("before.date must precede after.date")
    if "post_event" in dates and any(dates.get(key, dates["post_event"]) >= dates["post_event"]
                                     for key in ("pre_event_1", "pre_event_2")):
        mismatches.append("Both pre-event dates must precede post_event.date")
    parent = manifest_path.parent
    absent = sorted({str(p) for p in referenced_files(manifest, parent) if not p.is_file()})
    missing.extend(f"existing file: {p}" for p in absent)
    if not missing and not mismatches:
        mismatches.extend(raster_checks(manifest, contract, parent))
    return mismatches, sorted(set(missing)), ["Complete algorithm-specific validation, radiometry, quality masks and physical alignment"]


def evidence_summary(row):
    result = {key: row.get(key) for key in ("evaluation_id", "dataset_id", "evaluation_kind", "sample_count",
            "sample_unit", "metrics", "path", "sha256", "protocol", "weight_binding", "eligible_for_routing", "cost")}
    metrics = row.get("metrics", {})
    result["metrics"] = {key: value for key, value in metrics.items() if not isinstance(value, (dict, list))}
    for key, value in metrics.items():
        if isinstance(value, dict):
            result["metrics"][key] = {name: number for name, number in value.items()
                                      if not isinstance(number, (dict, list))}
    return result


def select_candidates(task_id, available_tools, *, profile=None, manifest=None, manifest_path=None,
                      dataset_id="", operation="detect", state_path="", registry=None):
    """Filter canonical deployed records. Historical test scores remain descriptive."""
    if task_id not in {f"T{i:02d}" for i in range(1, 19)}:
        raise ValueError("task_id must be T01 through T18")
    if not isinstance(available_tools, list) or any(not isinstance(tool, str) for tool in available_tools):
        raise ValueError("available_tools must be a list of discovered tool names")
    if profile is not None and manifest is not None:
        raise ValueError("Provide a direct image profile or an analysis manifest")
    registry = load_registry() if registry is None else registry
    contracts = read_json(CONTRACTS)["models"]
    candidates = []
    for key, model in registry["models"].items():
        if model.get("canonical_model_id") != key or model.get("operational_status") == "survey_only":
            continue
        contract = contracts.get(key, {})
        if task_id not in contract.get("tasks", model.get("task_ids", [])):
            continue
        operations = contract.get("operation_tools", {"detect": model["tool_id"]})
        tool = contract.get("task_tools", {}).get(task_id, operations.get(operation))
        row = {"model_id": key, "checkpoint_id": model.get("checkpoint_id"), "algorithm": model["algorithm"],
               "tool": tool, "service": model["service"], "status": "precheck_passed", "reasons": [],
               "missing_conditions": [], "remaining_checks": [], "input_requirements": model.get("input"),
               "output_labels": model.get("capabilities", {}).get("output_labels"),
               "evaluations": [], "reference_evidence": []}
        candidates.append(row)
        if model.get("operational_status") != "callable":
            row.update(status="blocked", reasons=[model.get("operational_status", "unavailable")])
            continue
        if tool is None:
            row.update(status="incompatible", reasons=[f"Supported operations: {', '.join(operations)}"])
            continue
        if tool not in available_tools:
            row.update(status="unavailable", reasons=["Tool is absent from the supplied discovery results"])
            continue
        changed = [str(ROOT / f["path"]) for f in model.get("checkpoint_files", [])
                   if not (ROOT / f["path"]).is_file() or digest(ROOT / f["path"]) != f["sha256"]]
        if changed:
            row.update(status="unavailable", reasons=["Checkpoint missing or changed", *changed])
            continue
        if operation == "update" and (not state_path or not Path(state_path).is_file()):
            row["missing_conditions"].append("existing state_path for S-CCD update")
        if manifest is not None:
            problems, missing, remaining = manifest_checks(manifest, contract, Path(manifest_path), operation)
            row["reasons"].extend(problems)
            row["missing_conditions"].extend(missing)
            row["remaining_checks"].extend(remaining)
        elif profile is not None and "image_before" in model.get("input_schema", {}).get("properties", {}):
            if not profile.get("compatible_rgb_pair"):
                row["reasons"].append("Requires same-size uint8 RGB image pair")
            if profile.get("before", {}).get("size") != model.get("native_size"):
                row["reasons"].append(f"Native input size requires {model.get('native_size')}")
            if profile.get("alignment", {}).get("status") in {"misaligned", "refused"}:
                row["reasons"].append("Input alignment check failed")
            if profile.get("alignment", {}).get("status") != "aligned":
                row["remaining_checks"].append("Independent alignment evidence")
        elif profile is not None:
            row["reasons"].append("Requires a task-specific analysis manifest")
            row["missing_conditions"].extend(contract.get("required", ["analysis_manifest"]))
        else:
            row["missing_conditions"].append("analysis_manifest" if contract.get("signature") else "image_before and image_after")
        if row["reasons"]:
            row["status"] = "incompatible"
        elif row["missing_conditions"]:
            row["status"] = "needs_input"
        seen = set()
        for evaluation in model.get("local_evaluations", []):
            if not evaluation.get("evaluation_id") or evaluation["evaluation_id"] in seen:
                continue
            seen.add(evaluation["evaluation_id"])
            if dataset_id and evaluation.get("dataset_id") != dataset_id:
                continue
            summary = evidence_summary(evaluation)
            row["evaluations"].append(summary)
            if (evaluation.get("eligible_for_routing") is True
                    and evaluation.get("subset_role") == "routing_reference"
                    and evaluation.get("weight_binding") == "exact_hash"
                    and evaluation.get("checkpoint_id") == model.get("checkpoint_id")
                    and dataset_id and evaluation["dataset_id"] == dataset_id):
                row["reference_evidence"].append(summary)
    compatible = [row["tool"] for row in candidates if row["status"] == "precheck_passed"]
    return {"task_id": task_id, "declared_dataset_id": dataset_id or None, "operation": operation,
            "decision": "candidates_available" if compatible else "needs_input" if any(r["status"] == "needs_input" for r in candidates) else "no_compatible_candidate",
            "compatible_tools": compatible, "candidates": candidates, "recommended_tool": None,
            "selection_contract_sha256": digest(CONTRACTS),
            "scope": "Task and input prechecks with local file/header verification. Dataset identity is caller-declared. Candidate order follows registry IDs. Model tools perform complete validation.",
            "recommendation_requirement": "Exact-domain frozen routing references and a task-specific selection policy"}
