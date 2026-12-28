"""Host entry point for a new, authorized Scene C upload. No model or network access during preparation."""
import argparse
from importlib import import_module
import json
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp
from zipfile import BadZipFile

from PIL.Image import DecompressionBombError
from rasterio.errors import RasterioError
from shapely.errors import ShapelyError

from agent_framework.domain_registry import load_registry
from agent_framework.mcp_bridge import load_services
from agent_framework.scene_intent import resolve_scene_intent
from agent_framework.scene_spatial import InputNeeded, check_pair, options_for, requested_metrics
from agent_framework.tool_selection import CONTRACTS, manifest_checks, referenced_files
from .assets import load_json, local_file, rebind_approved, snapshot
from .bindings import RGB_SERVICES, _pin, bind_targets, rgb_services, with_selector
from .buildings import bind_building
from .prepare import build_inputs
from .profiles import MODELS, PROFILES, choose


# Reuse existing validation code, not inference, whenever the host has the data
# dependencies. Native monitor libraries remain in their own service environments.
_VALIDATORS = {"open": "anychange", "damage": "changeos", "landslide": "bbunet",
               "urban": "fc_siam_diff", "hyperspectral": "hyperspectral_cva",
               "sar_triplet": "floodvit", "optical_water": "worldfloods", "spectral": "irmad",
               "hls_burn": "prithvi_burn", "significance": "m3c2", "distance": "c2c"}


def _check_manifest(profile, operation, path, contract):
    obj = load_json(path)
    problems, missing, _ = manifest_checks(obj, contract, path, operation)
    if problems or missing:
        raise InputNeeded("manifest_contract_unmet", *(missing or ["observation_metadata"]))
    if profile in _VALIDATORS:
        validator = import_module(f"algorithms.{_VALIDATORS[profile]}.inference")
        kwargs = {"query": operation == "point"} if profile == "open" else {}
        validator.prepare_inputs(str(path), **kwargs)
    elif profile == "historical":
        from algorithms.cold_monitor.inference import load_series
        load_series(str(path))
    elif profile == "crop_probabilities":
        from algorithms.dynamicworld_transition.inference import load_manifest
        load_manifest(path)
    elif profile == "sar_pair":
        from algorithms.sar_change.inference import validate_metadata, validate_policy
        for side in ("before", "after"):
            validate_metadata(obj[side], side)
        validate_policy(load_json(Path(obj["policy_path"])))
    elif profile == "new_flood":
        from algorithms.sar_flood.inference import load_policy, require_metadata
        for side in ("before", "after"):
            require_metadata(obj[side], side)
        load_policy(obj["policy_profile"])
    elif profile == "dnbr":
        from algorithms.burn_change.inference import SENSOR_BANDS
        permitted = SENSOR_BANDS.get(obj.get("sensor"), {})
        for side in ("before", "after"):
            obs = obj[side]
            if (obs["processing_level"] not in ("surface_reflectance", "toa_reflectance")
                    or obs["processing_level"] != obj["before"]["processing_level"]):
                raise InputNeeded("reflectance_level_mismatch", side + ".processing_level")
            if all(obs["nir"][k] == obs["swir2"][k] for k in ("path", "band")):
                raise InputNeeded("distinct_physical_bands_required", side + ".nir", side + ".swir2")
            for name in ("nir", "swir2"):
                band = obs[name]["band_name"]
                if band not in permitted.get(name, ()) or band != obj["before"][name]["band_name"]:
                    raise InputNeeded("band_order_mismatch", side + "." + name + ".band_name")


def _check_monitor(inputs, operation):
    """Reuse series validation without importing the service's native pyxccd extension."""
    from algorithms.sccd_monitor.inference import load_series, sha256

    first = load_series(inputs["manifest"]["path"])
    if operation != "update":
        clear = first["dates"][first["qa"] == 0]
        policy = first["policy"]
        if (len(clear) < max(2, policy["minimum_clear_observations"])
                or clear[-1] - clear[0] < policy["minimum_history_days"]):
            raise InputNeeded("insufficient_clear_history", "series")
    if operation == "initialize":
        return
    if operation == "chain":
        update = load_series(inputs["update"]["path"])
        previous = first
        last = first["dates"][-1]
        if update["as_of"] <= first["as_of"]:
            raise InputNeeded("invalid_update_date", "update_as_of")
    else:
        update = first
        previous = load_json(Path(inputs["state"]["path"]))
        last = previous["last_observation_ordinal"]
        if (type(last) is not int or previous.get("algorithm") != "official_pyxccd_sccd"
                or previous.get("arrays_sha256") != sha256(previous["arrays_path"])):
            raise InputNeeded("state_mismatch", "state", "state_arrays")
    if any(update[key] != previous.get(key) for key in ("identity", "identity_sha256", "policy", "policy_sha256")):
        raise InputNeeded("state_mismatch", "state", "identity")
    if update["dates"][0] <= last:
        raise InputNeeded("update_observations_not_new", "update_series" if operation == "chain" else "series")


def _special(work, question, task, profile, operation, requirement, files, facts, policy, manifests, assets,
             config, selector_python, checkpoint_root, aligned, products):
    model_id = MODELS[profile]
    record = load_registry()["models"][model_id]
    contract = json.loads(CONTRACTS.read_bytes())["models"][model_id]
    service = record["service"]
    try:
        available = load_services(Path(config))
    except (OSError, ValueError, KeyError) as exc:
        raise InputNeeded("product_not_deployed", "deployment.services") from exc
    if (task not in contract.get("tasks", record.get("task_ids", []))
            or record.get("operational_status") != "callable" or service not in available):
        raise InputNeeded("product_not_deployed", "deployment.services")
    if manifests is not None:
        if files or facts or policy is not None:
            raise InputNeeded("cannot_mix_manifest_and_raw_upload", "inputs")
        inputs = rebind_approved(work, manifests, assets or [])
    else:
        if assets:
            raise InputNeeded("unexpected_asset_list", "inputs")
        inputs = build_inputs(profile, operation, contract["signature"], files, facts, policy, work)
    expected = {"chain": {"manifest", "update"}, "update": {"manifest", "state"}}.get(operation, {"manifest"})
    if set(inputs) != expected:
        raise InputNeeded("input_roles_do_not_match_operation", *sorted(expected))
    refs = set()
    for role, pin in inputs.items():
        path = Path(pin["path"])
        doc = load_json(path)
        for p in referenced_files(doc, path.parent):
            if p.is_symlink() or not p.resolve(strict=True).is_relative_to(path.parent):
                raise InputNeeded("manifest_reference_outside_request", role)
            refs.add(p.resolve(strict=True))
        if role != "state":
            _check_manifest(profile, "update" if role == "update" else
                            "initialize" if operation == "chain" else operation, path, contract)
    if profile == "online":
        _check_monitor(inputs, operation)
    if profile == "open" and manifests is not None:
        # A pre-approved point must still match the requested image and operation.
        text = Path(question["path"]).read_text(encoding="utf-8-sig")
        choose(task, text, set(), load_json(Path(inputs["manifest"]["path"])), profile, operation)
    try:
        services = with_selector({service: available[service]}, selector_python, checkpoint_root)
    except (OSError, ValueError) as exc:
        raise InputNeeded("product_not_deployed", "deployment.services") from exc
    target = {"task_id": task, "operation": operation, "requirement": requirement, "services": list(services),
              "inputs": inputs, "assets": [_pin(p) for p in sorted(refs)], "confirm_alignment": aligned}
    if products:
        from agent_framework.scene_products import bind_products
        target["candidate_products"] = bind_products(
            profile, load_json(Path(inputs["manifest"]["path"])), "", products)
    return bind_targets(work, question, services, [target])


def _rgb(work, question, text, task, files, products, building_registration, building_backends,
         config, selector_python, checkpoint_root, building_references=None):
    missing = {"before", "after"} - files.keys()
    if missing:
        raise InputNeeded("missing_uploaded_files", *sorted(missing))
    if files.keys() - {"before", "after", "zones"}:
        raise InputNeeded("unexpected_file_roles", "before", "after")
    pair = {role: _pin(local_file(files[role])) for role in ("before", "after")}
    if pair["before"]["path"] == pair["after"]["path"]:
        raise InputNeeded("distinct_ordered_pair_required", "before", "after")
    opts = dict(products or {})
    if "zones" in opts:
        raise InputNeeded("use_authorized_zone_file", "zones")
    if "zones" in files:
        opts["zones"] = _pin(local_file(files["zones"]))
    if task == "T01" and building_registration and building_registration.get("source") == "s2looking" and (
            building_backends and "changer_s2looking" in building_backends):
        # Keep the existing 1024 service for full-sized pairs. An explicitly
        # installed SChanger can handle smaller pairs without resizing them.
        if "schanger" not in building_backends or min(check_pair(
                pair["before"]["path"], pair["after"]["path"])[:2]) >= 1024:
            opts.setdefault("tile_size", 1024)
    opts = options_for(task, pair["before"]["path"], pair["after"]["path"], text, opts)
    if task == "T01":
        return bind_building(work, question, pair, building_registration, building_backends, opts,
                             config=config, checkpoint_root=checkpoint_root, references=building_references)
    try:
        available = rgb_services(config, selector_python, checkpoint_root)
    except (OSError, ValueError, KeyError) as exc:
        raise InputNeeded("product_not_deployed", "deployment.services") from exc
    services = {k: v for k, v in available.items() if k == "domain_review" or k in RGB_SERVICES[task]}
    if len(services) < 2:
        raise InputNeeded("product_not_deployed", "deployment.services")
    target = {"task_id": task, "operation": "detect", "requirement": "standard", "inputs": pair,
              "services": list(services), "confirm_alignment": True, "spatial": opts}
    return bind_targets(work, question, services, [target])


def prepare_upload(question_file, files, *, work_root, config, selector_python, checkpoint_root,
                   confirm_alignment=False, facts=None, products=None, policy=None, policy_by_profile=None, profile=None,
                   operation=None, building_registration=None, building_backends=None, building_references=None,
                   approved_manifests=None, approved_assets=None, proposed_task_id=None):
    """Return private mcp_config only for a prepared request. The host owns paths, consent and deployment."""
    from mcp_services.scene_router.server import _MISALIGNED, _STRICT_REQUEST, _estimate_topic_conflicts

    work = None
    ready = False
    result = {"status": "needs_input", "task_id": None}
    try:
        q = local_file(question_file)
        if q.stat().st_size > 128 * 1024:
            raise InputNeeded("invalid_question", "question")
        approved = _pin(q)
        text = q.read_text(encoding="utf-8-sig")
        selected = resolve_scene_intent(text, proposed_task_id=proposed_task_id)
        task = selected.task_id
        result["task_id"] = task
        if selected.status != "resolved":
            return dict(result, status="needs_clarification", reason_code=selected.reason, fields=["question"])
        if task not in PROFILES:
            return dict(result, status="unsupported", reason_code="task_not_released")
        if task not in ("T07", "T16") and _MISALIGNED.search(text):
            raise InputNeeded("alignment_confirmation_conflict", "confirm_alignment", "aligned")
        if not isinstance(files, dict) or (facts is not None and not isinstance(facts, dict)):
            raise InputNeeded("invalid_upload_roles", "files", "facts")
        facts = facts or {}
        if ("aligned" in facts and facts["aligned"] is not True) or (
                isinstance(facts.get("registration"), dict) and facts["registration"].get("aligned") is False):
            raise InputNeeded("alignment_confirmation_conflict", "confirm_alignment", "aligned")
        if approved_manifests is not None and not profile:
            raise InputNeeded("approved_manifest_profile_required", "profile")
        profile, operation, requirement = choose(task, text, set(files), facts, profile, operation)
        result.update(profile=profile, operation=operation, requirement=requirement)
        if policy_by_profile is not None:
            if policy is not None or not isinstance(policy_by_profile, dict) or policy_by_profile.keys() - MODELS.keys():
                raise InputNeeded("invalid_policy_catalog", "deployment.policy_by_profile")
            if approved_manifests is None:
                policy = policy_by_profile.get(profile)
        if task in ("T01", "T02", "T03", "T04", "T05", "T06") and (
                _STRICT_REQUEST.search(text) or _estimate_topic_conflicts(text)):
            return dict(result, status="unavailable", reason_code="estimate_permission_conflict")
        if (profile not in ("historical", "online", "hls_burn") and confirm_alignment is not True):
            raise InputNeeded("alignment_confirmation_required", "confirm_alignment")
        if profile != "rgb" and (products or requested_metrics(text) or "zones" in files):
            from agent_framework.scene_products import CANDIDATES
            if profile not in CANDIDATES:
                return dict(result, status="unsupported", reason_code="specialist_spatial_output_not_bound")
            products = dict(products or {})
            if "zones" in products:
                raise InputNeeded("use_authorized_zone_file", "zones")
            if "zones" in files:
                files = files.copy()
                products["zones"] = _pin(local_file(files.pop("zones")))
            metrics = products.get("metrics", [])
            if not isinstance(metrics, list) or not all(isinstance(k, str) for k in metrics):
                raise InputNeeded("invalid_metrics", "metrics")
            products["metrics"] = sorted(requested_metrics(text) | set(metrics))
        work = Path(mkdtemp(prefix="scene-", dir=Path(work_root).resolve(strict=True)))
        question = _pin(snapshot(q, work / "question.txt", approved["sha256"]))
        if profile == "rgb":
            if approved_manifests is not None or approved_assets or policy is not None or facts:
                raise InputNeeded("unexpected_rgb_metadata", "profile", "products")
            mcp_config = _rgb(work, question, text, task, files, products, building_registration,
                              building_backends, config, selector_python, checkpoint_root, building_references)
        else:
            mcp_config = _special(work, question, task, profile, operation, requirement, files, facts, policy,
                                  approved_manifests, approved_assets, config, selector_python, checkpoint_root,
                                  confirm_alignment is True, products)
        config_hash = _pin(mcp_config)["sha256"]
        ready = True
        return dict(result, status="ready", mcp_config=str(mcp_config), mcp_sha256=config_hash,
                    reason_code="host_binding_created")
    except InputNeeded as exc:
        status = "needs_input"
        if exc.code in ("product_conflict", "operation_conflict", "operation_required", "product_required",
                        "open_mode_conflict", "point_not_allowed_in_automatic", "point_phase_conflict"):
            status = "needs_clarification"
        elif any(k.startswith("deployment.") for k in exc.fields):
            status = "unavailable"
        elif exc.code == "comparison_requires_optical_rgb_pair":
            status = "unsupported"
        return dict(result, status=status, reason_code=exc.code, fields=exc.fields)
    except ImportError:
        return dict(result, status="unavailable", reason_code="preparation_dependency_missing",
                    fields=["deployment.environment"])
    except (DecompressionBombError, RasterioError, ShapelyError):
        return dict(result, reason_code="invalid_or_oversized_spatial_input", fields=["files", "products"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError, BadZipFile, RuntimeError):
        return dict(result, reason_code="invalid_input_or_product_metadata", fields=["files", "facts"])
    finally:
        if work and not ready:
            # Only the directory uniquely created here, never the caller's inputs.
            rmtree(work, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--host-request", type=Path, required=True,
                        help="Trusted private host JSON only. Never use an uploaded file as this configuration.")
    args = parser.parse_args()
    try:
        result = prepare_upload(**load_json(local_file(args.host_request)))
    except (OSError, ValueError, TypeError, RuntimeError):
        result = {"status": "unavailable", "reason_code": "invalid_host_request", "fields": ["deployment.request"]}
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] == "ready" else 2


if __name__ == "__main__":
    raise SystemExit(main())
