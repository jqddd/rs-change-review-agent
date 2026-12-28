"""Build specialist manifests from authorized local assets and explicit observation facts."""
from math import isclose, isfinite
from pathlib import Path

from agent_framework.mcp_bridge import ROOT
from agent_framework.scene_spatial import InputNeeded, digest
from .assets import Assets, load_json, local_file, metadata_only, parse_day, series, snapshot
from .bindings import _write


def required(obj, fields, prefix=""):
    keys = fields.split()
    missing = [prefix + k for k in keys if not isinstance(obj, dict) or obj.get(k) in (None, "", [])]
    if missing:
        raise InputNeeded("metadata_required", *missing)
    return {k: obj[k] for k in keys}


def observation(facts, role, header=None):
    common, individual = facts.get("common", {}), facts.get(role, {})
    if not isinstance(common, dict) or not isinstance(individual, dict) or "date" in common:
        raise InputNeeded("per_observation_facts_required", role)
    obj = {**common, **individual}
    if header and header["date"]:
        if obj.setdefault("date", header["date"]) != header["date"]:
            raise InputNeeded("conflicting_acquisition_dates", role + ".date")
    parse_day(obj.get("date"), role + ".date")
    return obj


def policy_for(profile, folder, policy):
    if profile in ("hls_burn", "sar_triplet"):
        if policy is not None:
            raise InputNeeded("unexpected_policy", "deployment.policy")
        return {}
    if policy is None:
        raise InputNeeded("approved_policy_required", "deployment.policy")
    if profile in ("spectral", "distance", "optical_water"):
        value = policy if isinstance(policy, dict) else load_json(local_file(policy))
        metadata_only(value)
        return {"policy": value}
    source = local_file(policy)
    if source.suffix.lower() != ".json" or source.stat().st_size > 2_000_000:
        raise InputNeeded("invalid_policy_file", "deployment.policy")
    p = snapshot(source, folder / "approved-policy.json")
    if not isinstance(load_json(p), dict):
        raise InputNeeded("invalid_policy_file", "deployment.policy")
    if profile == "new_flood":
        return {"policy_profile": str(p)}
    result = {"policy_path": str(p)}
    if profile in ("crop_probabilities", "online", "historical"):
        result["policy_sha256"] = digest(p)
    return result


def bundled_policies():
    """Return paths only. The deployment must explicitly approve profiles before binding them."""
    profiles = {"open": "anychange", "landslide": "bbunet", "historical": "cold", "dnbr": "dnbr",
                "urban": "fc_siam_diff", "hyperspectral": "hyperspectral_cva", "significance": "m3c2",
                "sar_pair": "sar_change", "online": "sccd"}
    result = {key: ROOT / "configs" / "policies" / f"{name}_research_v1.json"
              for key, name in profiles.items()}
    result["damage"] = ROOT / "algorithms" / "changeos" / "policy.json"
    result["crop_probabilities"] = ROOT / "algorithms" / "dynamicworld_transition" / "policies" / "experimental_v1.json"
    return result


def _rgb(profile, assets, facts, obj):
    for role in ("before", "after"):
        head = assets.raster(role, count=3, size=256 if profile == "open" else 1024)
        info = observation(facts, role, head)
        if (head["dtypes"] != ("uint8",) * 3 or info.get("sensor_type") != "optical"
                or info.get("unit") != "digital_number_0_255"):
            raise InputNeeded("optical_rgb_confirmation_required", role + ".sensor_type", role + ".unit")
        order = info.get("band_order")
        if head["colors"] == ["red", "green", "blue"] and order is None:
            order = ["R", "G", "B"]
        if order != ["R", "G", "B"] or any(
                str(v).upper() in ("R", "G", "B") and str(v).upper() != order[i]
                for i, v in enumerate(head["bands"])):
            raise InputNeeded("explicit_rgb_order_required", role + ".band_order")
        obj[role] = dict(path=str(head["path"]), date=info["date"], unit=info["unit"], band_order=order,
                         valid_mask=assets.mask(role, head["path"], info, full=profile == "open"))
        if profile == "open":
            obj[role]["sensor_type"] = "optical"


def _band_source(assets, role, layer, meta, header, day, prefix):
    """A separate file must still be one of this phase's explicitly authorized uploads."""
    key = layer.get("file_role", role)
    if key != role and not key.startswith(role + "_"):
        raise InputNeeded("phase_specific_band_required", prefix + "file_role")
    head = assets.raster(key) if key != role else header
    band = meta["band"]
    if (head is None or type(band) is not int or not 1 <= band <= head["count"]
            or head["date"] not in (None, day)):
        raise InputNeeded("invalid_band_binding", prefix + "band")
    for field, default in (("scale", 1), ("offset", 0)):
        value, declared = meta[field], head[field][band - 1]
        if (type(value) not in (int, float) or not isfinite(value)
                or (declared != default and not isclose(value, declared, rel_tol=1e-6))):
            raise InputNeeded("band_calibration_conflict", prefix + field)
    return head


def _layers(profile, assets, role, info, header):
    """Honor explicit per-band details or unambiguous labels in a single multiband image."""
    layers = info.get("bands")
    if layers is None and header and profile in ("landslide", "urban"):
        labels = info.get("band_order", header["bands"])
        if len(labels) != header["count"] or not all(labels):
            raise InputNeeded("band_order_required", role + ".band_order")
        props = required(info, "scale offset unit", role + ".")
        layers = [dict(props, band=i, band_name=name) for i, name in enumerate(labels, 1)]
    if not isinstance(layers, list) or not layers:
        raise InputNeeded("band_metadata_required", role + ".bands")
    expected = None
    if profile in ("landslide", "urban"):
        model = "bbunet" if profile == "landslide" else "fc_siam_diff"
        config = load_json(ROOT / "algorithms" / model / "checkpoint.json")
        expected = config["bands"]
        if len(layers) != len(expected):
            raise InputNeeded("wrong_band_count", role + ".bands")
    result, seen = [], set()
    for index, layer in enumerate(layers):
        prefix = f"{role}.bands[{index}]."
        meta = required(layer, "band scale offset unit", prefix)
        head = _band_source(assets, role, layer, meta, header, info["date"], prefix)
        band = meta["band"]
        if (head["path"], band) in seen:
            raise InputNeeded("invalid_band_binding", prefix + "band")
        seen.add((head["path"], band))
        if profile == "hyperspectral":
            meta.update(required(layer, "band_id wavelength_nm fwhm_nm good_band", prefix))
            if type(meta["good_band"]) is not bool:
                raise InputNeeded("invalid_band_quality", prefix + "good_band")
        else:
            meta.update(required(layer, "band_name", prefix))
            description = head["bands"][band-1]
            if meta["band_name"] != expected[index] or (description in expected and description != expected[index]):
                raise InputNeeded("band_order_mismatch", prefix + "band_name")
            if profile == "urban":
                resolution = config["native_resolution_m"][index]
                if layer.get("native_resolution_m", resolution) != resolution:
                    raise InputNeeded("band_resolution_mismatch", prefix + "native_resolution_m")
                meta["native_resolution_m"] = resolution
        result.append(dict(meta, path=str(head["path"])))
    return result


def _terrain(assets, facts):
    info = facts.get("terrain", {})
    result = required(info, "aspect_encoding", "terrain.")
    paths = []
    for name in ("elevation", "slope", "aspect"):
        props = required(info.get(name), "band scale offset unit", "terrain." + name + ".")
        header = assets.raster(name if name in assets.files else "terrain")
        if type(props["band"]) is not int or not 1 <= props["band"] <= header["count"]:
            raise InputNeeded("invalid_terrain_band", name)
        paths.append(header["path"])
        result[name] = dict(props, path=str(header["path"]))
    result["valid_mask"] = assets.mask("terrain", paths[0] if len(set(paths)) == 1 else None, info)
    return result


def _band_pair(profile, assets, facts, obj):
    if profile != "hyperspectral":
        obj.update(required(facts, "sensor"))
    if profile == "urban":
        obj.update(required(facts, "normalization_context window"))
    if profile == "hyperspectral":
        obj.update(required(facts, "band_policy normalization"))
    for role in ("before", "after"):
        header = assets.raster(role, size=256 if profile == "landslide" else None) if role in assets.files else None
        info = observation(facts, role, header)
        item = required(info, "date processing_level", role + ".")
        if profile == "hyperspectral":
            item.update(required(info, "sensor sensor_type radiometric_harmonization_id", role + "."))
        if profile == "dnbr":
            for name in ("nir", "swir2"):
                prefix = role + "." + name + "."
                channel = required(info.get(name), "band band_name scale offset", prefix)
                head = _band_source(assets, role, info[name], channel, header, info["date"], prefix)
                label = head["bands"][channel["band"] - 1]
                if channel["band_name"] in head["bands"] and label != channel["band_name"]:
                    raise InputNeeded("band_order_mismatch", prefix + "band_name")
                item[name] = dict(channel, path=str(head["path"]))
            paths = {item[k]["path"] for k in ("nir", "swir2")}
        else:
            item["bands"] = _layers(profile, assets, role, info, header)
            paths = {layer["path"] for layer in item["bands"]}
        if header and str(header["path"]) not in paths:
            raise InputNeeded("unused_observation_file", role)
        item["valid_mask"] = assets.mask(role, Path(next(iter(paths))) if len(paths) == 1 else None, info)
        obj[role] = item
    if profile == "landslide":
        obj["terrain"] = _terrain(assets, facts)


def _sar(profile, assets, facts, obj):
    fields = ("date sensor source_id instrument_mode polarization orbit_direction relative_orbit "
              "units radiometric_calibrated terrain_corrected")
    if profile == "sar_pair":
        fields += " band scale offset frequency_band geometry_id calibration"
    for role in ("before", "after"):
        head = assets.raster(role, count=1)
        info = observation(facts, role, head)
        item = required(info, fields, role + ".")
        if profile == "sar_pair":
            item["valid_mask"] = assets.mask(role, head["path"], info)
        obj[role] = dict(item, path=str(head["path"]))
    for k in fields.split():
        if k not in ("date", "source_id", "scale", "offset", "units") and obj["before"][k] != obj["after"][k]:
            raise InputNeeded("sar_geometry_or_sensor_mismatch", k)
    if profile == "new_flood":
        for name, keys in (("slope", "units source_id"), ("permanent_water", "reference_end_date source_id"),
                           ("pre_event_water", "reference_date source_id")):
            head = assets.raster(name, count=1)
            obj[name] = dict(required(facts.get(name), keys, name + "."), path=str(head["path"]))
        obj["valid_mask"] = assets.mask("", Path(obj["before"]["path"]), {})
        if "data_kind" in facts:
            obj["data_kind"] = facts["data_kind"]


def _multidomain(profile, assets, facts, obj):
    fields = {
        "sar_triplet": ("product preprocessing_profile orbit_direction relative_orbit geometry_id"),
        "optical_water": "processing_level scale offset",
        "hls_burn": "processing_profile scale offset",
        "spectral": "modality scale offset",
    }
    roles = {"sar_triplet": ("pre_event_1", "pre_event_2", "post_event"),
             "hls_burn": ("observation",)}.get(profile, ("before", "after"))
    if len(roles) > 1:
        obj["aligned"] = True  # Only after the host confirmed alignment.
    for role in roles:
        head = assets.raster(role, size={"sar_triplet": 224, "hls_burn": 512}.get(profile))
        info = observation(facts, role, head)
        item = required(info, "date sensor unit " + fields[profile], role + ".")
        labels = info.get("band_ids", head["bands"])
        bands = info.get("bands", list(range(1, head["count"] + 1)))
        if (not isinstance(labels, list) or not all(isinstance(k, str) and k for k in labels)
                or not isinstance(bands, list) or len(bands) != len(labels)
                or any(type(b) is not int or not 1 <= b <= head["count"] for b in bands)
                or len(set(bands)) != len(bands) or len(set(labels)) != len(labels)):
            raise InputNeeded("explicit_band_ids_required", role + ".band_ids")
        for label, b in zip(labels, bands):
            if head["bands"][b-1] in labels and head["bands"][b-1] != label:
                raise InputNeeded("band_order_mismatch", role + ".band_ids")
        obj[role] = dict(item, path=str(head["path"]), bands=bands, band_ids=labels,
                         valid_mask=assets.mask(role, head["path"], info))


def _pointcloud(profile, assets, facts, obj):
    for role in ("before", "after"):
        item = required(observation(facts, role), "date coordinate_system format", role + ".")
        required(item["coordinate_system"], "type id unit vertical_reference", role + ".coordinate_system.")
        if item["format"] != "xyz_csv" or item["coordinate_system"]["unit"] != "metre":
            raise InputNeeded("xyz_metre_frame_required", role)
        obj[role] = dict(item, path=str(assets.take(role, {".csv"})))
    if obj["before"]["coordinate_system"] != obj["after"]["coordinate_system"]:
        raise InputNeeded("pointcloud_frame_conflict", "coordinate_system")
    if profile == "distance":
        obj.update(required(facts, "common_coverage_verified registration_error_m"), aligned=True)
        if obj["common_coverage_verified"] is not True:
            raise InputNeeded("pointcloud_coverage_required", "common_coverage_verified")
    else:
        obj["registration"] = required(facts.get("registration"), "aligned error_m error_source", "registration.")


def _dynamic_world(assets, facts, obj):
    from algorithms.dynamicworld_transition.inference import BANDS, DATASET
    obj.update(required(facts, "dataset probability_band_order windows source"))
    if obj["dataset"] != DATASET or obj["probability_band_order"] != BANDS:
        raise InputNeeded("dynamic_world_product_required", "dataset", "probability_band_order")
    required(obj["source"], "kind description", "source.")
    entries = facts.get("observations")
    if not isinstance(entries, list) or not entries:
        raise InputNeeded("probability_observations_required", "observations")
    obj["observations"] = []
    for i, item in enumerate(entries):
        role = f"obs_{i}"
        head = assets.raster(role, count=9)
        obs = required(item, "id period date", role + ".")
        if head["date"] not in (None, obs["date"]):
            raise InputNeeded("conflicting_acquisition_dates", role + ".date")
        obj["observations"].append(dict(obs, probabilities=str(head["path"]),
                                         valid_mask=assets.mask(role, head["path"], item)))


def build_inputs(profile, operation, signature, files, facts, policy, work):
    """No input role, service name or output path can be injected through metadata."""
    metadata_only(facts)
    assets = Assets(work, files)
    obj = dict(schema_version="0.1", **{k: v for k, v in signature.items() if "." not in k})
    obj.update(policy_for(profile, assets.root, policy))
    if "source" in facts:
        obj["source"] = facts["source"]
    if profile in ("online", "historical"):
        obj.update(required(facts, "identity as_of"))
        required(obj["identity"], "pixel_id sensor processing_level bands units spatial_reference", "identity.")
        parse_day(obj["as_of"], "as_of")
        obj["series_path"] = series(assets, "series")
    elif profile == "crop_probabilities":
        _dynamic_world(assets, facts, obj)
    elif profile in ("distance", "significance"):
        _pointcloud(profile, assets, facts, obj)
    elif profile in ("open", "damage"):
        _rgb(profile, assets, facts, obj)
        if operation == "point":
            point = required(facts.get("point"), "x y temporal coordinate_system", "point.")
            if (point["temporal"] not in ("before", "after") or point["coordinate_system"] != "pixel_xy_zero_based"
                    or any(type(point[k]) not in (int, float) or not 0 <= point[k] < 256 for k in ("x", "y"))):
                raise InputNeeded("invalid_original_pixel_point", "point")
            obj["point"] = point
    elif profile in ("landslide", "urban", "hyperspectral", "dnbr"):
        _band_pair(profile, assets, facts, obj)
    elif profile in ("new_flood", "sar_pair"):
        _sar(profile, assets, facts, obj)
    else:
        _multidomain(profile, assets, facts, obj)
    if "before" in obj and "after" in obj:
        before = parse_day(obj["before"]["date"], "before.date")
        after = parse_day(obj["after"]["date"], "after.date")
        if before >= after:
            raise InputNeeded("invalid_temporal_order", "before.date", "after.date")
        if profile in ("landslide", "damage", "new_flood"):
            event = parse_day(facts.get("event_date"), "event_date")
            if not before < event <= after:
                raise InputNeeded("event_date_out_of_range", "event_date")
            obj["event_date"] = event.isoformat()
    pins = {"manifest": _write(assets.root / "manifest.json", obj)}
    if operation == "chain":
        new_date = parse_day(facts.get("update_as_of"), "update_as_of")
        if new_date <= parse_day(obj["as_of"], "as_of"):
            raise InputNeeded("invalid_update_date", "update_as_of")
        update = dict(obj, series_path=series(assets, "update_series"), as_of=new_date.isoformat())
        pins["update"] = _write(assets.root / "update.json", update)
    if operation == "update":
        assets.require("state", "state_arrays")
        state = load_json(assets.take("state", {".json"}))
        arrays = assets.take("state_arrays", {".npz"})
        if (state.get("arrays_sha256") != digest(arrays) or state.get("identity") != obj["identity"]
                or state.get("policy_sha256") != obj["policy_sha256"]):
            raise InputNeeded("state_mismatch", "state", "state_arrays", "identity")
        state["arrays_path"] = str(arrays)
        pins["state"] = _write(assets.root / "approved-state.json", state)
    assets.finish()
    return pins
