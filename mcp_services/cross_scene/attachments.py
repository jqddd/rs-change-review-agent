"""Resolve a question and authorized attachment IDs without trusting paths in a web form."""
from copy import deepcopy
import csv
import json
from pathlib import Path
import re
from shutil import rmtree
from tempfile import mkdtemp

import rasterio
from rasterio.errors import RasterioError

from agent_framework.mcp_bridge import ROOT
from agent_framework.scene_intent import positive_clauses, resolve_scene_intent
from agent_framework.scene_spatial import InputNeeded
from .assets import _acquisition, _tiff, load_json, local_file, metadata_only, parse_day, snapshot
from .profiles import PROFILES, choose
from .uploads import prepare_upload


# Only the host, not the public request, provides deployment settings, authorization
# decisions, the file whitelist and private monitor state.
_FIELDS = {"question", "roles", "dates", "valid_for", "facts", "products", "profile", "operation", "priority"}
_ID = re.compile(r"[A-Za-z0-9_-]{1,80}")
_ROLE = re.compile(r"[a-z][a-zA-Z0-9_]{0,63}")
_PAIR = ("before", "after")
# KuroSiwo assigns PRE1 to the more recent of the two pre-event scenes.
_TRIPLET = ("pre_event_2", "pre_event_1", "post_event")


def _priority(text, requested):
    """Honor explicit preferences without changing the selector or its scoring."""
    phrases = {
        "precision": r"少误报|降低误报|减少误报|精确率优先|优先精确率|优先查准率",
        "recall": r"少漏检|减少漏检|降低漏检|少漏报|召回率优先|优先召回率|优先查全率",
        "speed": r"速度优先|优先速度|优先考虑速度|耗时优先",
    }
    found = {name for name, pattern in phrases.items() for clause in positive_clauses(text)
             if re.search(pattern, clause) and not re.search(r"不(?:要|必|用|需|求|优先|考虑)|并非|无需|忽略", clause)}
    if requested:
        found.add(requested)
    if len(found) > 1:
        raise InputNeeded("priority_conflict", "priority")
    return next(iter(found), "balanced")


def _pins(uploads, folder):
    # The browser may still be replacing an upload. Parse only the exact bytes
    # authorized at intake. Ignore original filenames except for the file format.
    folder.mkdir(mode=0o700)
    if not isinstance(uploads, dict) or not uploads:
        raise InputNeeded("missing_uploaded_files", "uploads")
    items, physical = {}, set()
    for key, pin in uploads.items():
        if (not isinstance(key, str) or not _ID.fullmatch(key) or not isinstance(pin, dict)
                or set(pin) != {"path", "sha256"} or not isinstance(pin["sha256"], str)
                or not re.fullmatch("[0-9a-f]{64}", pin["sha256"])):
            raise InputNeeded("invalid_attachment_pin", "deployment.uploads")
        path = local_file(pin["path"])
        stat = path.stat()
        if (stat.st_dev, stat.st_ino) in physical:
            raise InputNeeded("duplicate_attachment", "uploads")
        physical.add((stat.st_dev, stat.st_ino))
        ext = path.suffix.lower()
        if ext in (".tif", ".tiff", ".png", ".jpg", ".jpeg") and (
                any(Path(str(path) + s).exists() for s in (".msk", ".aux.xml", ".ovr", "w"))
                or any(path.with_suffix(s).exists() for s in (".wld", ".tab", ".tfw", ".pgw", ".jgw"))):
            raise InputNeeded("unregistered_raster_sidecar", "uploads")
        if not re.fullmatch(r"\.[a-z0-9]{1,12}", ext):
            raise InputNeeded("file_extension_required", "uploads")
        items[key] = snapshot(path, folder / f"attachment-{len(items)}{ext}", pin["sha256"])
    return items


def _header(path):
    """Read only the explicitly supplied file. Never guess dates from names or mtimes."""
    if path.suffix.lower() not in {".tif", ".tiff"}:
        return {}
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_PAM_ENABLED="NO"):
        with _tiff(path) as ds:
            tags = ds.tags()
            header = {"date": _acquisition(tags), "labels": list(ds.descriptions),
                      "scales": ds.scales, "offsets": ds.offsets}
            # Exact semantic fields only. No inference of calibration, authorization,
            # cloud-free coverage, processing level or orbit from pixel values.
            for tag in ("SENSOR", "PROCESSING_LEVEL", "PROCESSING_PROFILE", "POLARIZATION",
                        "ORBIT_DIRECTION", "INSTRUMENT_MODE", "UNIT", "SENSOR_TYPE", "FREQUENCY_BAND",
                        "GEOMETRY_ID", "CALIBRATION", "PRODUCT", "PREPROCESSING_PROFILE", "SOURCE_ID"):
                if tags.get(tag):
                    header[tag.lower()] = tags[tag]
            if re.fullmatch(r"[0-9]{1,9}", tags.get("RELATIVE_ORBIT", "")):
                header["relative_orbit"] = int(tags["RELATIVE_ORBIT"])
            for tag in ("RADIOMETRIC_CALIBRATED", "TERRAIN_CORRECTED"):
                if tags.get(tag, "").lower() in {"true", "false"}:
                    header[tag.lower()] = tags[tag].lower() == "true"
            if len(set(ds.units)) == 1 and ds.units[0]:
                _put(header, "unit", ds.units[0])
            if header["date"] is None:
                del header["date"]
            return header


def _put(record, field, value, name=None):
    if value is not None and record.setdefault(field, value) != value:
        code = "conflicting_acquisition_dates" if field == "date" else "conflicting_observation_metadata"
        raise InputNeeded(code, name or field)


def _date_slots(slots, free, role_names, headers):
    missing = [r for r in role_names if r not in slots]
    if not free:
        return
    if len(free) != len(missing):
        raise InputNeeded("attachment_roles_required", "roles", *missing)
    if len(missing) == 1:
        slots[missing[0]] = next(iter(free))
        return
    if any(not headers[k].get("date") for k in free):
        raise InputNeeded("observation_order_required", "roles", "dates")
    dates = {headers[k]["date"]: k for k in free}
    if len(dates) != len(free):
        raise InputNeeded("observation_order_required", "roles", "dates")
    for role, day in zip(missing, sorted(dates)):
        slots[role] = dates[day]


def _probability_slots(slots, free, headers, facts):
    """Match Dynamic World observations to two declared seasonal windows."""
    from algorithms.dynamicworld_transition.inference import BANDS

    observations = facts.get("observations")
    if observations is None:
        # Generate internal IDs, never infer dated acquisitions from sort order.
        assigned = {k for k in slots if re.fullmatch(r"obs_\d+", k)}
        names = [f"obs_{i}" for i in range(len(free) + len(assigned))]
        if assigned - set(names):
            raise InputNeeded("attachment_roles_required", "roles")
        observations = [{} for _ in names]
        facts["observations"] = observations
        _date_slots(slots, free, names, headers)
    elif isinstance(observations, list) and observations:
        by_day = {}
        for key in free:
            day = headers[key].get("date")
            if not day or day in by_day:
                raise InputNeeded("probability_dates_required", "dates", "observations")
            by_day[day] = key
        for i, obs in enumerate(observations):
            role = f"obs_{i}"
            if role not in slots:
                if obs.get("date") not in by_day:
                    raise InputNeeded("probability_dates_required", "dates", role)
                slots[role] = by_day.pop(obs["date"])
    else:
        raise InputNeeded("probability_observations_required", "observations")

    windows = facts.get("windows", {})
    ranges = {}
    for period in ("before", "after"):
        window = windows.get(period, {})
        ranges[period] = tuple(parse_day(window.get(k), f"windows.{period}.{k}") for k in ("start", "end"))
    seen = set()
    for i, obs in enumerate(observations):
        role = f"obs_{i}"
        head = headers[slots[role]]
        _put(obs, "date", head.get("date"), role + ".date")
        day = parse_day(obs.get("date"), role + ".date")
        periods = [p for p, (start, end) in ranges.items() if start <= day <= end]
        if day in seen or len(periods) != 1:
            raise InputNeeded("probability_dates_required", "windows", role + ".date")
        seen.add(day)
        obs.setdefault("id", role)
        _put(obs, "period", periods[0], role + ".period")
        # A partial set of descriptions cannot establish the order of all epochs.
        labels = head.get("labels", [])
        if labels and any(label and label != expected for label, expected in zip(labels, BANDS)):
            raise InputNeeded("band_order_mismatch", role, "probability_band_order")
    if observations and all(headers[slots[f"obs_{i}"]].get("labels") == BANDS for i in range(len(observations))):
        _put(facts, "probability_band_order", BANDS)


def _calibration(info, head, index, role):
    result = {}
    for field, default in (("scale", 1), ("offset", 0)):
        value = head[field + "s"][index]
        if value == default and field not in info:
            raise InputNeeded("band_calibration_required", role + "." + field)
        result[field] = info.get(field, value)
    return result


def _split_bands(task, slots, free, headers, facts, valid):
    """Group exactly two acquisitions of individually labelled, single-band GeoTIFFs."""
    days = {}
    for key in free:
        head = headers[key]
        day, labels = head.get("date"), head.get("labels")
        if not day or not labels or len(labels) != 1 or not labels[0]:
            raise InputNeeded("split_band_metadata_required", "roles", "dates", "band_order")
        bands = days.setdefault(day, {})
        if labels[0] in bands:
            raise InputNeeded("duplicate_spectral_band", "roles", "dates", "band_order")
        bands[labels[0]] = key
    if len(days) != 2:
        raise InputNeeded("observation_order_required", "roles", "dates")
    for role, day in zip(_PAIR, sorted(days)):
        info = {**facts.get("common", {}), **facts.get(role, {})}
        _put(info, "date", day, role + ".date")
        _put(facts, "sensor", info.get("sensor"))
        by_name = days[day]
        for key in by_name.values():
            _put(facts, "sensor", headers[key].get("sensor"))
            for name in ("processing_level", "unit"):
                _put(info, name, headers[key].get(name), role + "." + name)
        if task == "T09":
            from algorithms.burn_change.inference import SENSOR_BANDS
            pair = SENSOR_BANDS.get(facts.get("sensor"))
            if not pair:
                raise InputNeeded("metadata_required", "sensor")
            names = []
            for purpose, allowed in pair.items():
                matches = set(by_name) & allowed
                if len(matches) != 1:
                    raise InputNeeded("physical_band_required", role + "." + purpose)
                names.append((purpose, matches.pop()))
        else:
            model = "bbunet" if task == "T10" else "fc_siam_diff"
            order = load_json(ROOT / "algorithms" / model / "checkpoint.json")["bands"]
            names = [(f"band_{i}", band) for i, band in enumerate(order)]
        if set(by_name) != {name for _, name in names}:
            raise InputNeeded("band_order_mismatch", role + ".bands")
        layers = []
        for purpose, name in names:
            slot, key = role + "_" + purpose, by_name[name]
            _put(slots, slot, key, "roles")
            layer = dict(file_role=slot, band=1, band_name=name, **_calibration(info, headers[key], 0, role))
            if task == "T09":
                _put(info, purpose, layer, role + "." + purpose)
            else:
                layers.append(dict(layer, unit=info.get("unit")))
        if layers:
            _put(info, "bands", layers, role + ".bands")
        facts[role] = info
        # A shared mask is meaningful only when associated with every band.
        mask = role + "_valid"
        if any(k in valid for k in by_name.values()):
            masks = {valid.pop(k, None) for k in by_name.values()}
            if len(masks) != 1 or None in masks or mask in slots:
                raise InputNeeded("joint_valid_mask_required", mask)
            slots[mask] = masks.pop()
        if mask not in slots:
            raise InputNeeded("joint_valid_mask_required", mask)
        if headers[slots[mask]].get("date") not in (None, day):
            raise InputNeeded("invalid_mask_association", mask)


def _resolve(task, request, paths, headers, facts):
    slots, valid, dates = (request.get(k, {}) for k in ("roles", "valid_for", "dates"))
    if not all(isinstance(d, dict) for d in (slots, valid, dates)):
        raise InputNeeded("invalid_attachment_mapping", "roles", "dates", "valid_for")
    if (any(not isinstance(k, str) or not _ROLE.fullmatch(k) or k in ("state", "state_arrays") for k in slots)
            or any(not isinstance(k, str) or k not in paths
                   for k in (*slots.values(), *valid, *valid.values(), *dates))):
        raise InputNeeded("unknown_attachment", "roles", "dates", "valid_for")
    slots, valid = dict(slots), dict(valid)
    observed = [key for role, key in slots.items() if not role.endswith("_valid")]
    if len(set(observed)) != len(observed):
        raise InputNeeded("duplicate_attachment", "roles")
    if set(observed) & {key for role, key in slots.items() if role.endswith("_valid")}:
        raise InputNeeded("invalid_mask_association", "roles")
    for key, day in dates.items():
        parse_day(day, "dates." + key)
        _put(headers[key], "date", day, "dates." + key)
    free = paths.keys() - set(slots.values()) - set(valid.values())
    # Auxiliary files (masks, terrain, zones, states, etc.) must be identified.
    # A mask ID may be shared deliberately, but can never serve as its own source.
    if set(valid.values()) & (set(valid) | set(slots.values())):
        raise InputNeeded("invalid_mask_association", "valid_for")
    if task in ("T07", "T16"):
        _date_slots(slots, free, ("series",), headers)
    elif task == "T06" and ("observations" in facts or facts.get("dataset") == "GOOGLE/DYNAMICWORLD/V1"
                            or request.get("profile") == "crop_probabilities"):
        _probability_slots(slots, free, headers, facts)
    elif task in {"T09", "T10", "T14"} and len(free) > 2 and not set(_PAIR) & slots.keys():
        _split_bands(task, slots, free, headers, facts, valid)
    elif task == "T09" and len(free) == 1 and not slots.keys() - {"observation_valid", "zones"}:
        profile, _, _ = choose(task, request["question"], {"observation"}, facts, request.get("profile"))
        if profile == "dnbr":
            raise InputNeeded("missing_uploaded_files", "before", "after")
        slots["observation"] = next(iter(free))
    elif task == "T08" and (len(free) == 3 or set(slots) & set(_TRIPLET)
                            or request.get("profile") == "sar_triplet"):
        if free and "post_event" not in slots and not facts.get("event_date"):
            raise InputNeeded("event_or_roles_required", "roles", "event_date")
        _date_slots(slots, free, _TRIPLET, headers)
    else:
        _date_slots(slots, free, _PAIR, headers)

    valid_roles = set(_PAIR + _TRIPLET + ("observation", "terrain"))
    for key, support in valid.items():
        match = [r for r, k in slots.items() if k == key and (r in valid_roles or re.fullmatch(r"obs_\d+", r))]
        if len(match) != 1 or match[0] + "_valid" in slots:
            raise InputNeeded("invalid_mask_association", "valid_for")
        slots[match[0] + "_valid"] = support
    if set(slots.values()) != set(paths):
        raise InputNeeded("attachment_roles_required", "roles")
    for role, key in slots.items():
        if role.endswith("_valid") and role[:-6] in slots:
            main = slots[role[:-6]]
            day = headers[main].get("date")
            if re.fullmatch(r"obs_\d+", role[:-6]):
                day = day or facts["observations"][int(role[4:-6])].get("date")
            else:
                day = day or facts.get(role[:-6], {}).get("date")
            if main == key or (headers[key].get("date") and day and headers[key]["date"] != day):
                raise InputNeeded("invalid_mask_association", role)
    return slots


def _band_pair(info, head, sensor, role):
    """Generate dNBR indices only when both physical bands are identified uniquely."""
    from algorithms.burn_change.inference import SENSOR_BANDS

    if not head.get("labels") or sensor not in SENSOR_BANDS:
        return
    labels = info.get("band_order", head["labels"])
    if not isinstance(labels, list) or len(labels) != len(head["labels"]):
        raise InputNeeded("band_order_required", role + ".band_order")
    for name, supported in SENSOR_BANDS[sensor].items():
        if name in info:
            continue
        found = [i for i, label in enumerate(labels) if label in supported]
        if len(found) != 1:
            raise InputNeeded("physical_band_required", role + "." + name)
        i = found[0]
        info[name] = {"band": i + 1, "band_name": labels[i], **_calibration(info, head, i, role)}


def _enrich(profile, slots, paths, headers, facts):
    main = {"sar_triplet": _TRIPLET, "hls_burn": ("observation",)}.get(profile, _PAIR)
    if profile == "crop_probabilities":
        return
    if profile == "hls_burn" and "observation" not in slots:
        raise InputNeeded("product_conflict", "profile", "observation")
    if profile == "dnbr" and "observation" in slots:
        raise InputNeeded("missing_uploaded_files", "before", "after")
    days = []
    for role in main:
        if role not in slots:
            continue
        key = slots[role]
        head = headers[key]
        info = {**facts.get("common", {}), **facts.get(role, {})}
        _put(info, "date", head.get("date"), role + ".date")
        if info.get("date"):
            days.append(parse_day(info["date"], role + ".date"))
        if profile == "rgb":
            continue
        keys = ["sensor", "processing_level", "processing_profile", "sensor_type", "unit"]
        if profile in {"sar_pair", "sar_triplet", "new_flood"}:
            keys.extend(("polarization", "orbit_direction", "relative_orbit", "instrument_mode", "frequency_band",
                         "geometry_id", "calibration", "product", "preprocessing_profile", "source_id",
                         "radiometric_calibrated", "terrain_corrected"))
        for k in keys:
            field = "units" if k == "unit" and profile in {"new_flood", "sar_pair"} else k
            _put(info, field, head.get(k), role + "." + field)
        if profile in {"dnbr", "landslide", "urban"}:
            _put(facts, "sensor", info.get("sensor"))
        if profile == "dnbr":
            _band_pair(info, head, facts.get("sensor"), role)
        elif profile in ("distance", "significance") and paths[key].suffix.lower() == ".csv":
            with paths[key].open(encoding="utf-8-sig", newline="") as stream:
                if next(csv.reader([stream.readline(256)]), []) == ["x", "y", "z"]:
                    _put(info, "format", "xyz_csv", role + ".format")
        facts[role] = info
    if profile == "sar_triplet" and len(days) == 3:
        # Explicit PRE1/PRE2 assignments come from the provider. Never swap them.
        days[:2] = sorted(days[:2])
    if len(days) == len(main) and any(a >= b for a, b in zip(days, days[1:])):
        raise InputNeeded("invalid_temporal_order", "roles", "dates")
    if profile == "sar_triplet" and facts.get("event_date") and len(days) == 3:
        if not days[1] < parse_day(facts["event_date"], "event_date") <= days[2]:
            raise InputNeeded("event_date_out_of_range", "event_date", "roles")


def prepare_attachments(request, uploads, *, work_root, config, selector_python, checkpoint_root,
                        confirm_alignment=False, policy_by_profile=None, building_registration=None,
                        building_backends=None, building_references=None, monitor_state=None, proposed_task_id=None):
    """Bind a web request to host-authorized, immutable attachment pins. No execution."""
    task = private = None
    keep = False
    try:
        if (not isinstance(request, dict) or request.keys() - _FIELDS
                or not isinstance(request.get("question"), str) or not request["question"].strip()
                or len(request["question"].encode()) > 128 * 1024
                or request.get("priority", "balanced") not in ("balanced", "precision", "recall", "speed")):
            raise InputNeeded("invalid_public_request", "question", "request")
        if len(json.dumps(request, ensure_ascii=False, allow_nan=False).encode("utf-8")) > 2_000_000:
            raise InputNeeded("invalid_public_request", "request")
        text = request["question"]
        selection = resolve_scene_intent(text, proposed_task_id=proposed_task_id)
        task = selection.task_id
        if selection.status != "resolved":
            return dict(status="needs_clarification", task_id=task, reason_code=selection.reason, fields=["question"])
        if task not in PROFILES:
            return dict(status="unsupported", task_id=task, reason_code="task_not_released")
        priority = _priority(text, request.get("priority"))
        facts = deepcopy(request.get("facts", {}))
        products = request.get("products", {})
        if not isinstance(facts, dict) or not isinstance(products, dict) or "zones" in products:
            raise InputNeeded("invalid_public_request", "facts", "products")
        metadata_only(facts)
        metadata_only(products)
        if not isinstance(facts.get("common", {}), dict) or "date" in facts.get("common", {}):
            raise InputNeeded("per_observation_facts_required", "dates")
        try:
            private = Path(mkdtemp(dir=Path(work_root).resolve(strict=True), prefix="intake-"))
        except (OSError, TypeError, ValueError) as exc:
            raise InputNeeded("private_storage_unavailable", "deployment.work_root") from exc
        paths = _pins(uploads, private / "uploads")
        heads = {key: _header(path) for key, path in paths.items()}
        slots = _resolve(task, request, paths, heads, facts)
        files = {r: paths[k] for r, k in slots.items()}
        # Use explicit sensor metadata as evidence, not as an authorization decision.
        if task == "T08" and "before" in slots and heads[slots["before"]].get("sensor"):
            _put(facts.setdefault("before", {}), "sensor", heads[slots["before"]]["sensor"], "before.sensor")
        hint = request.get("profile")
        if task == "T09" and not hint and "before_nir" in files:
            hint = "dnbr"
        profile, operation, _ = choose(task, text, set(files), facts, hint, request.get("operation"))
        _enrich(profile, slots, paths, heads, facts)
        if profile == "online" and operation == "update":
            if not isinstance(monitor_state, dict) or set(monitor_state) != {"monitor_state", "monitor_arrays"}:
                raise InputNeeded("monitor_state_required", "deployment.monitor_state")
            state = _pins({k: {f: v[f] for f in ("path", "sha256")} for k, v in monitor_state.items()},
                          private / "state")
            files.update(state=state["monitor_state"], state_arrays=state["monitor_arrays"])
        elif monitor_state is not None:
            raise InputNeeded("unexpected_monitor_state", "deployment.monitor_state")
        q = private / "question.txt"
        q.write_text(text, encoding="utf-8")
        result = prepare_upload(
            q, files, work_root=private, config=config, selector_python=selector_python,
            checkpoint_root=checkpoint_root, confirm_alignment=confirm_alignment, facts=facts,
            products=products, policy_by_profile=policy_by_profile, profile=profile,
            operation=operation, building_registration=building_registration,
            building_backends=building_backends, building_references=building_references,
            proposed_task_id=proposed_task_id)
        if result["status"] == "ready":
            result.update(roles=slots, priority=priority, request_root=str(private))
            keep = True
        return result
    except InputNeeded as exc:
        status = "needs_input"
        if exc.code in {"priority_conflict", "product_conflict", "operation_conflict", "operation_required", "product_required",
                        "open_mode_conflict", "point_not_allowed_in_automatic", "point_phase_conflict"}:
            status = "needs_clarification"
        elif any(k.startswith("deployment.") for k in exc.fields):
            status = "unavailable"
        return dict(status=status, task_id=task, reason_code=exc.code, fields=exc.fields)
    except ImportError:
        return dict(status="unavailable", task_id=task, reason_code="preparation_dependency_missing",
                    fields=["deployment.environment"])
    except (OSError, RasterioError, UnicodeError, ValueError, TypeError, KeyError, AttributeError, IndexError,
            OverflowError, RuntimeError, csv.Error):
        return dict(status="needs_input", task_id=task, reason_code="invalid_attachment_metadata",
                    fields=["roles", "dates", "facts"])
    finally:
        if private is not None and not keep:
            rmtree(private, ignore_errors=True)
